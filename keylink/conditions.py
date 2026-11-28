"""The ten conditions of the link experiment as equal-length batches, and per-item state collection.

Direction A->B (sender A = ctx.sender, receiver B = ctx.receiver). Every item is tokenised twice:

- sender side, A's tokenizer: sender input [P_A] + msg_A. The slot count is n = len(msg_A), and the sent states
  are A's h[la] at positions 1..n;
- receiver side, B's tokenizer: the text prompt, the no-message prompt and the link prompt [P_B] + [filler] * n + qry_B,
  all with the same qry_B.

With ctx.sender None, n = len(msg_B), and only the conditions that need no sender can be built (the cross-family
script builds self_link this way).

What the slots of the link prompt hold at h_B[lb] (vectors are float32 [B, n, d_B]):

  text               no slots: [P] + msg + qry, nothing injected
  no_message         no slots: [P] + qry, nothing injected
  self_link          B's own h[lb] at the message positions of [P_B] + msg_B (asserts len(msg_B) == n)
  link               maps["link"].apply(A's sent states)
  empty_slots        the fillers, nothing injected
  mean_only          maps["link"].mu_B at every slot
  wrong_message      maps["link"].apply(A's sent states for the partner item's message)
  shuffled_rotation  maps["shuffled"].apply(A's sent states)
  random_rotation    maps["random"].apply(A's sent states)
  random_states      mu_B + g * ||z_hat - mu_B|| / ||g|| per slot, z_hat = maps["link"].apply(A's sent states),
                     g ~ N(0, I) drawn from a generator seeded by (ctx.seed, item id, receiver layer), so the
                     draw is independent of batch size and batch composition

The wrong-message partner of an item is its `wrong_id` for a Qwen sender and its `wrong_id_llama` for a Llama sender
(same split and relation, same sender message token count, different answer). It must be among `items`.

Every meta row: item_id, relation, answer, answer_first_id and pool_first_ids (the relation's pool from ctx.pools,
first tokens under the receiver tokenizer), condition, n_slots (the item's n, in every condition). link and
wrong_message rows add wrong_item_id and alt_answers {"wrong": partner answer}. Rows with injected vectors add
inj_norm (mean L2 norm of the row's injected vectors over slots) and, when receiver states are available,
native_norm (mean L2 norm of B's own message states at the same layer).

Row-order safety: the vectors of row i are computed from row i's item id (or its partner's) alone, looked up by id
and never by position, and stacked afterwards; so they are also bit-identical under any batch size or composition.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from keylink.data.madeup import WRONG_FIELD, first_token_id, pool_first_ids
from keylink.evalloop import Batch
from keylink.hf import LM, Injection, get_states
from keylink.maps import LinkMap
from keylink.prompts import Enc, encode, length_buckets, link_ids, nomsg_ids, sender_ids, slot_positions, text_ids

CONDITIONS = ["text", "no_message", "self_link", "link", "empty_slots", "mean_only", "wrong_message",
              "shuffled_rotation", "random_rotation", "random_states"]
NO_SLOTS = ("text", "no_message")                      # prompts without slots
NOT_INJECTED = ("text", "no_message", "empty_slots")
MAP_KIND = {"link": "link", "wrong_message": "link", "random_states": "link", "mean_only": "link",
            "shuffled_rotation": "shuffled", "random_rotation": "random"}
SENT = ("link", "wrong_message", "shuffled_rotation", "random_rotation", "random_states")  # need sender states
WITH_PARTNER = ("link", "wrong_message")
FAMILY = {"qwen2": "qwen", "llama": "llama"}           # HF model_type -> made-up-facts tokenizer family


@dataclass
class Ctx:
    """Everything fixed for one direction and layer pair.

    pools ({relation: [answers]}, madeup.load_pools): build_batches needs it for the restricted-choice fields and
    raises without it.
    """

    sender: LM | None
    receiver: LM
    la: int
    lb: int
    maps: dict[str, LinkMap]
    filler: int
    seed: int
    pools: dict[str, list[str]] | None = None


class States(dict):
    """{item_id: Tensor [n_layers, n, d]} float32 on cpu from one model; `layers` names the n_layers axis, `key` the model."""

    def __init__(self, key: str, layers: Sequence[int], data: Mapping[str, Tensor]) -> None:
        super().__init__(data)
        self.key = key
        self.layers = tuple(layers)

    def at(self, item_id: str, layer: int) -> Tensor:
        """States of one item at one layer: [n, d]."""
        assert layer in self.layers, f"states of {self.key} hold layers {self.layers}, not {layer}"
        assert item_id in self, f"states of {self.key} have no item {item_id!r}"
        return self[item_id][self.layers.index(layer)]


def family(lm: LM) -> str:
    """Tokenizer family of `lm` ("qwen" or "llama") from its HF model_type."""
    mt = lm.model.config.model_type
    assert mt in FAMILY, f"{lm.key}: model_type {mt!r} has no made-up-facts partner field (known: {sorted(FAMILY)})"
    return FAMILY[mt]


def partner_field(sender: LM) -> str:
    """The item field naming the wrong-message partner for this sender: wrong_id (Qwen) or wrong_id_llama (Llama)."""
    return WRONG_FIELD[family(sender)]


def _by_id(items: Sequence[dict]) -> dict[str, dict]:
    """{id: item}; asserts the ids are unique."""
    by_id = {it["id"]: it for it in items}
    assert len(by_id) == len(items), f"duplicate item ids among {len(items)} items"
    return by_id


@torch.no_grad()
def collect_states(lm: LM, items: list[dict], layers: Sequence[int], batch_size: int) -> States:
    """h[l] at message positions 1..n of [P] + msg_ids (lm's tokenizer) for every item, in one length-bucketed pass.

    Returns States {item_id: Tensor [len(layers), n, d]} float32 on cpu, in item order.
    """
    by_id = _by_id(items)
    layers = list(layers)
    seqs = [sender_ids(lm.prefix_id, encode(lm.tok, it["message"], it["query"])) for it in items]
    out: dict[str, Tensor] = {}
    for idx in length_buckets([len(s) for s in seqs], batch_size):
        h = get_states(lm, torch.tensor([seqs[i] for i in idx]), layers)
        stacked = torch.stack([h[l][:, 1:] for l in layers], dim=1).float().cpu()  # [B, n_layers, n, d]
        for j, i in enumerate(idx):
            out[items[i]["id"]] = stacked[j].clone()
    return States(lm.key, layers, {iid: out[iid] for iid in by_id})


@dataclass
class _Row:
    """One item prepared for one condition: receiver encoding, slot count, prompt ids, partner (or None)."""

    item: dict
    enc: Enc
    n: int
    ids: list[int]
    partner: dict | None


def _map(ctx: Ctx, kind: str) -> LinkMap:
    """ctx.maps[kind]."""
    assert kind in ctx.maps, f"ctx has no {kind!r} map (has {sorted(ctx.maps)})"
    return ctx.maps[kind]


def _check_ctx(ctx: Ctx, cond: str) -> None:
    """Assert ctx can build `cond`: layer ranges, maps (shape, kind, layers), filler, pools."""
    rec = ctx.receiver
    assert isinstance(ctx.filler, int) and 0 <= ctx.filler < len(rec.tok), f"filler {ctx.filler!r} is not a {rec.key} token id"
    assert ctx.pools is not None, "Ctx.pools is required ({relation: [answers]}, e.g. madeup.load_pools(cfg))"
    if cond not in NOT_INJECTED:
        assert 0 <= ctx.lb < rec.n_blocks, f"receiver layer {ctx.lb} outside 0..{rec.n_blocks - 1} of {rec.key}"
    if cond in SENT:
        assert ctx.sender is not None, f"condition {cond!r} needs a sender"
        assert 0 <= ctx.la < ctx.sender.n_blocks, (
            f"sender layer {ctx.la} outside 0..{ctx.sender.n_blocks - 1} of {ctx.sender.key}")
    if cond in MAP_KIND:
        kind = MAP_KIND[cond]
        m = _map(ctx, kind)
        assert m.d_B == rec.d_model, f"{kind} map has d_B {m.d_B}, receiver {rec.key} has {rec.d_model}"
        if ctx.sender is not None:
            assert m.d_A == ctx.sender.d_model, f"{kind} map has d_A {m.d_A}, sender {ctx.sender.key} has {ctx.sender.d_model}"
        mk = m.meta["kind"]
        assert (mk == kind) if kind in ("shuffled", "random") else (mk not in ("shuffled", "random")), (
            f"ctx {kind!r} map has kind {mk!r}")
        for side, want in (("la", ctx.la), ("lb", ctx.lb)):
            got = m.meta.get(side)
            assert got is None or got == want, f"{kind} map was fitted for {side}={got}, ctx needs {want}"


def _rows(cond: str, items: Sequence[dict], ctx: Ctx) -> list[_Row]:
    """Encode every item for `cond`: receiver Enc, n (sender token count, or receiver's without a sender), prompt, partner."""
    by_id, rec, snd = _by_id(items), ctx.receiver, ctx.sender
    n_of = {}
    if snd is not None:
        n_of = {it["id"]: len(encode(snd.tok, it["message"], it["query"]).msg_ids) for it in items}
    rows = []
    for it in items:
        enc = encode(rec.tok, it["message"], it["query"])
        n = n_of[it["id"]] if snd is not None else len(enc.msg_ids)
        if cond == "text":
            ids = text_ids(rec.prefix_id, enc)
        elif cond == "no_message":
            ids = nomsg_ids(rec.prefix_id, enc)
        else:
            ids = link_ids(rec.prefix_id, enc, ctx.filler, n_slots=n)
        if cond == "self_link":
            assert len(enc.msg_ids) == n, (
                f"self_link needs equal slot counts: item {it['id']!r} has {n} sender tokens and {len(enc.msg_ids)} receiver tokens")
        rows.append(_Row(item=it, enc=enc, n=n, ids=ids, partner=_partner(it, by_id, n_of, ctx) if cond in WITH_PARTNER else None))
    return rows


def _partner(it: dict, by_id: Mapping[str, dict], n_of: Mapping[str, int], ctx: Ctx) -> dict:
    """The item's wrong-message partner, after checking it: another item, same relation, same sender n, an answer
    with a different first token under the receiver tokenizer."""
    assert ctx.sender is not None, "a wrong-message partner needs a sender"
    fld = partner_field(ctx.sender)
    pid = it[fld]
    assert pid != it["id"], f"item {it['id']!r}: {fld} is the item itself"
    assert pid in by_id, (f"item {it['id']!r}: partner {pid!r} ({fld}) is not among the items; "
                          "pass the full split or a subset closed under partners (keylink.runner.spread)")
    p = by_id[pid]
    assert p["relation"] == it["relation"], f"item {it['id']!r}: partner {pid!r} has relation {p['relation']!r}"
    assert n_of[pid] == n_of[it["id"]], (
        f"item {it['id']!r}: partner {pid!r} has {n_of[pid]} sender tokens, the item {n_of[it['id']]} ({fld} must match lengths)")
    tok = ctx.receiver.tok
    assert first_token_id(tok, p["answer"]) != first_token_id(tok, it["answer"]), (
        f"item {it['id']!r}: partner answer {p['answer']!r} shares the first token of {it['answer']!r}")
    return p


def _check_states(st: object, role: str, lm: LM, layers: Sequence[int], need: Mapping[str, int]) -> States:
    """Assert `st` are States of `lm` holding `layers` for every item id in `need` with need[id] positions."""
    assert isinstance(st, States), f"states[{role!r}] must be States from collect_states, got {type(st).__name__}"
    assert st.key == lm.key, f"states[{role!r}] come from {st.key!r}, ctx {role} is {lm.key!r}"
    missing_l = [l for l in layers if l not in st.layers]
    assert not missing_l, f"states[{role!r}] hold layers {st.layers}, missing {missing_l}"
    missing = [i for i in need if i not in st]
    assert not missing, f"states[{role!r}] lack {len(missing)} items, e.g. {missing[:3]}"
    for iid, n in need.items():
        assert tuple(st[iid].shape) == (len(st.layers), n, lm.d_model), (
            f"states[{role!r}][{iid!r}] has shape {tuple(st[iid].shape)}, expected {(len(st.layers), n, lm.d_model)}")
    return st


def _seed(seed: int, item_id: str, layer: int) -> int:
    """A 63-bit generator seed from (ctx.seed, item id, receiver layer), stable across runs and hosts."""
    digest = hashlib.sha256(f"{seed}|{item_id}|{layer}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def _random_states(zhat: Tensor, mu_B: Tensor, seed: int) -> Tensor:
    """random_states for one item: mu_B + g ||zhat - mu_B|| / ||g|| per slot, g ~ N(0, I) from `seed`.
    zhat [n, d] -> [n, d]."""
    g = torch.randn(zhat.shape, generator=torch.Generator().manual_seed(seed)).to(zhat.device)
    return mu_B + g * ((zhat - mu_B).norm(dim=-1, keepdim=True) / g.norm(dim=-1, keepdim=True))


def _on(m: LinkMap, dev: torch.device) -> LinkMap:
    """`m` with its tensors on `dev` (no copy if they are there already)."""
    return LinkMap(R=m.R.to(dev), s=m.s, mu_A=m.mu_A.to(dev), mu_B=m.mu_B.to(dev), meta=m.meta)


def _row_vectors(cond: str, r: _Row, m: LinkMap | None, ctx: Ctx, snd: States | None, rec: States | None) -> Tensor:
    """Vectors for receiver layer lb of one row, computed from that row's item (or its partner) alone, so they do
    not depend on the batch: float32 [n, d_B] on the receiver device. `m` is the map of the condition's kind."""
    dev, iid, lb = ctx.receiver.device, r.item["id"], ctx.lb
    if cond == "self_link":
        v = rec.at(iid, lb).to(dev)
    elif cond == "mean_only":
        v = m.mu_B.expand(r.n, -1).clone()
    else:
        v = m.apply(snd.at(r.partner["id"] if cond == "wrong_message" else iid, ctx.la).to(dev))
        if cond == "random_states":
            v = _random_states(v, m.mu_B, _seed(ctx.seed, iid, lb))
    assert tuple(v.shape) == (r.n, ctx.receiver.d_model) and v.dtype == torch.float32, (
        f"item {iid!r}: {cond} vectors {tuple(v.shape)} {v.dtype}, expected ({r.n}, {ctx.receiver.d_model}) float32")
    return v


def _vectors(cond: str, rows: Sequence[_Row], ctx: Ctx, m: LinkMap | None, snd: States | None,
             rec: States | None) -> dict[int, Tensor]:
    """{lb: float32 [B, n, d_B] on the receiver device}; row i is built from row i's item."""
    assert len({r.n for r in rows}) == 1, "rows of one batch must share the slot count"
    return {ctx.lb: torch.stack([_row_vectors(cond, r, m, ctx, snd, rec) for r in rows])}


def build_batches(cond: str, items: list[dict], ctx: Ctx, batch_size: int, states: dict | None = None) -> Iterator[Batch]:
    """Equal-length batches of condition `cond` for every item exactly once (see the module docstring).

    states: {"sender": States, "receiver": States} from collect_states, reused across calls. "sender" must hold
    la for every item (and partner) when cond needs sent states; "receiver", if given, must hold lb for every item,
    feeds self_link and native_norm. With states None, the states cond needs are computed here (and native_norm is
    reported only for self_link).
    Batches group prompts of identical length (and, for slot prompts, identical n), in order of first appearance.
    """
    assert cond in CONDITIONS, f"unknown condition {cond!r}; known: {CONDITIONS}"
    assert items, "no items"
    _check_ctx(ctx, cond)
    rows = _rows(cond, items, ctx)
    injected = cond not in NOT_INJECTED
    snd_layers = [ctx.la]
    rec_layers = [ctx.lb]
    snd_st = rec_st = None
    if cond in SENT:
        need = {r.item["id"]: r.n for r in rows} | {r.partner["id"]: r.n for r in rows if r.partner is not None}
        if states is None:
            snd_st = collect_states(ctx.sender, [r.item for r in rows], snd_layers, batch_size)
        else:
            assert "sender" in states, f"states lack 'sender', which {cond!r} needs"
            snd_st = _check_states(states["sender"], "sender", ctx.sender, snd_layers, need)
    if injected:
        need_rec = {r.item["id"]: len(r.enc.msg_ids) for r in rows}
        if states is not None and "receiver" in states:
            rec_st = _check_states(states["receiver"], "receiver", ctx.receiver, rec_layers, need_rec)
        elif cond == "self_link":
            assert states is None, "states lack 'receiver', which self_link needs"
            rec_st = collect_states(ctx.receiver, [r.item for r in rows], rec_layers, batch_size)
    m = _on(_map(ctx, MAP_KIND[cond]), ctx.receiver.device) if cond in MAP_KIND else None
    pools = {}
    for rel in sorted({r.item["relation"] for r in rows}):
        assert rel in ctx.pools, f"ctx.pools has no pool for relation {rel!r}"
        pools[rel] = pool_first_ids(ctx.receiver.tok, ctx.pools[rel])
    keys = [len(r.ids) if cond in NO_SLOTS else (len(r.ids), r.n) for r in rows]
    for idx in length_buckets(keys, batch_size):
        batch = [rows[i] for i in idx]
        meta = [_meta(cond, r, pools[r.item["relation"]], ctx) for r in batch]
        injection = None
        if injected:
            vectors = _vectors(cond, batch, ctx, m, snd_st, rec_st)
            inj = torch.stack([v.norm(dim=-1) for v in vectors.values()]).mean(dim=(0, 2)).tolist()  # [B]
            for j, (mt, r) in enumerate(zip(meta, batch)):
                mt["inj_norm"] = inj[j]
                if rec_st is not None:
                    mt["native_norm"] = torch.stack([rec_st.at(r.item["id"], l) for l in rec_layers]).norm(dim=-1).mean().item()
            pos = torch.tensor([slot_positions(batch[0].n)] * len(batch), dtype=torch.long)
            injection = Injection(positions=pos, vectors=vectors)
        yield Batch(input_ids=torch.tensor([r.ids for r in batch], dtype=torch.long), injection=injection, meta=meta)


def _meta(cond: str, r: _Row, pool_ids: list[int], ctx: Ctx) -> dict:
    """The meta dict of one row (inj_norm and native_norm are added by build_batches)."""
    it = r.item
    a_id = first_token_id(ctx.receiver.tok, it["answer"])
    assert a_id in pool_ids, f"item {it['id']!r}: answer {it['answer']!r} is not in the {it['relation']!r} pool"
    meta = {"item_id": it["id"], "relation": it["relation"], "answer": it["answer"], "answer_first_id": a_id,
            "pool_first_ids": pool_ids, "condition": cond, "n_slots": r.n}
    if r.partner is not None:
        meta["wrong_item_id"] = r.partner["id"]
        meta["alt_answers"] = {"wrong": r.partner["answer"]}
    return meta

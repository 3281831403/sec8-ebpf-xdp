"""A tiny XDP program model: opcode parsing, a static verifier, packet loading,
interpretation and a staged run machine.

A run walks ``received -> parsed -> verified -> loaded -> executed -> judged``.
"""

from __future__ import annotations

import copy

STAGES = ("received", "parsed", "verified", "loaded", "executed", "judged")
VERDICTS = {0: "aborted", 1: "drop", 2: "pass", 3: "tx", 4: "redirect"}
OPS = ("mov", "add", "ldx", "jeq", "jgt", "exit")
FIELDS = {
    "mov": {"op", "reg", "imm"},
    "add": {"op", "reg", "imm"},
    "ldx": {"op", "reg", "off", "size"},
    "jeq": {"op", "reg", "imm", "jump"},
    "jgt": {"op", "reg", "imm", "jump"},
    "exit": {"op"},
}
MAX_REG = 9
MAX_INSNS = 64
MAX_STEPS = 512
MIN_PACKET = 14
MAX_PACKET = 1500
MAX_IMM = 0xFFFFFFFF

_HEX = set("0123456789abcdef")


def _integer(value, what, low, high):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("%s must be an integer" % what)
    if not low <= value <= high:
        raise ValueError("%s is out of range" % what)
    return value


def _instruction(raw):
    if not isinstance(raw, dict):
        raise ValueError("instructions must be mappings")
    op = raw.get("op")
    if not isinstance(op, str) or op not in OPS:
        raise ValueError("unknown opcode")
    if set(raw) != FIELDS[op]:
        raise ValueError("instruction fields are wrong for %s" % op)
    insn = {"op": op}
    if op != "exit":
        insn["reg"] = _integer(raw["reg"], "register", 0, MAX_REG)
    if op in ("mov", "add"):
        insn["imm"] = _integer(raw["imm"], "immediate", 0, MAX_IMM)
    elif op in ("jeq", "jgt"):
        insn["imm"] = _integer(raw["imm"], "immediate", 0, MAX_IMM)
        insn["jump"] = _integer(raw["jump"], "jump", 1, MAX_INSNS)
    elif op == "ldx":
        insn["off"] = _integer(raw["off"], "packet offset", 0, MAX_PACKET)
        if isinstance(raw["size"], bool) or raw["size"] not in (1, 2, 4):
            raise ValueError("load size must be one, two or four bytes")
        insn["size"] = raw["size"]
    return insn


def parse_program(lines):
    """Validate a program listing and normalize every instruction."""
    if not isinstance(lines, (list, tuple)) or not lines:
        raise ValueError("a program needs instructions")
    if len(lines) > MAX_INSNS:
        raise ValueError("program is too long")
    return [_instruction(raw) for raw in lines]


def verify_program(instructions):
    """Statically verify a program before it can touch a packet."""
    if not isinstance(instructions, (list, tuple)) or not instructions:
        raise ValueError("a program needs instructions")
    if len(instructions) > MAX_INSNS:
        raise ValueError("program is too long")
    insns = parse_program(instructions)
    exits = [index for index, insn in enumerate(insns) if insn["op"] == "exit"]
    if len(exits) != 1:
        raise ValueError("a program needs exactly one exit")
    last = len(insns) - 1
    if exits[0] != last:
        raise ValueError("the exit instruction must be last")
    for index, insn in enumerate(insns):
        if insn["op"] in ("jeq", "jgt"):
            target = index + insn["jump"]
            if target > last:
                raise ValueError("jump target falls outside the program")
    offsets = []
    for index, insn in enumerate(insns):
        if insn["op"] == "ldx":
            offsets.append(insn["off"])
    if any(later < earlier for earlier, later in zip(offsets, offsets[1:])):
        raise ValueError("packet load offsets must not decrease")
    if not any(insn["op"] in ("mov", "add", "ldx") and insn["reg"] == 0 for insn in insns[:-1]):
        raise ValueError("r0 must be set before exit")
    return {"program": insns, "stage": "verified", "exits": len(exits)}


def load_packet(text):
    """Validate a hexadecimal packet and return it with its length."""
    if not isinstance(text, str) or not text:
        raise ValueError("packet must be lowercase hex")
    if len(text) % 2:
        raise ValueError("packet must contain whole bytes")
    if any(char not in _HEX for char in text):
        raise ValueError("packet must be lowercase hex")
    length = len(text) // 2
    if not MIN_PACKET <= length <= MAX_PACKET:
        raise ValueError("packet length is out of range")
    return {"data": text, "length": length}


def verdict_name(code):
    """Return the verdict name of a numeric code."""
    if not isinstance(code, int) or isinstance(code, bool) or code not in VERDICTS:
        raise ValueError("unknown verdict code")
    return VERDICTS[code]


def execute(program, packet):
    """Interpret a verified program over one packet."""
    if not isinstance(program, dict) or program.get("stage") != "verified":
        raise ValueError("execution needs a verified program")
    if not isinstance(packet, dict) or "data" not in packet or "length" not in packet:
        raise ValueError("execution needs a loaded packet")
    insns = program["program"]
    data = bytes.fromhex(packet["data"])
    regs = [0] * 10
    pc = 0
    steps = 0
    while pc < len(insns):
        steps += 1
        if steps > MAX_STEPS:
            raise ValueError("program did not terminate")
        insn = insns[pc]
        op = insn["op"]
        if op == "mov":
            regs[insn["reg"]] = insn["imm"]
            pc += 1
        elif op == "add":
            regs[insn["reg"]] = (regs[insn["reg"]] + insn["imm"]) & MAX_IMM
            pc += 1
        elif op == "ldx":
            end = insn["off"] + insn["size"]
            if end > len(data):
                raise ValueError("packet read is out of bounds")
            regs[insn["reg"]] = int.from_bytes(data[insn["off"]:end], "big")
            pc += 1
        elif op == "jeq":
            pc += insn["jump"] if regs[insn["reg"]] == insn["imm"] else 1
        elif op == "jgt":
            pc += insn["jump"] if regs[insn["reg"]] > insn["imm"] else 1
        else:
            verdict = verdict_name(regs[0])
            return {
                "verdict": regs[0],
                "name": verdict,
                "steps": steps,
                "length": packet["length"],
            }
    raise ValueError("program has no exit")


def open_run(lines, packet):
    """Open a run session in the received stage."""
    if not isinstance(lines, (list, tuple)):
        raise ValueError("a program must be a sequence")
    if not isinstance(packet, str):
        raise ValueError("packet must be a hex string")
    return {
        "stage": "received",
        "lines": copy.deepcopy(list(lines)),
        "packet_text": packet,
        "program": None,
        "verified": None,
        "packet": None,
        "result": None,
        "summary": None,
    }


def advance_run(session, stage, payload=None):
    """Move a run session exactly one stage forward."""
    if not isinstance(session, dict) or session.get("stage") not in STAGES:
        raise ValueError("session must be a live run")
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError("unknown stage")
    current = STAGES.index(session["stage"])
    target = STAGES.index(stage)
    if target != current + 1:
        raise ValueError("run stages advance one step at a time")
    state = copy.deepcopy(session)
    if payload is not None:
        raise ValueError("run stages take no payload")
    if stage == "parsed":
        state["program"] = parse_program(state["lines"])
    elif stage == "verified":
        state["verified"] = verify_program(state["program"])
    elif stage == "loaded":
        state["packet"] = load_packet(state["packet_text"])
    elif stage == "executed":
        state["result"] = execute(state["verified"], state["packet"])
    else:
        state["summary"] = {
            "verdict": state["result"]["verdict"],
            "name": verdict_name(state["result"]["verdict"]),
            "steps": state["result"]["steps"],
            "length": state["result"]["length"],
            "verified": True,
        }
    state["stage"] = stage
    return state


def run_program(lines, packet):
    """Parse, verify, load, execute and judge in one call."""
    session = open_run(lines, packet)
    session = advance_run(session, "parsed")
    session = advance_run(session, "verified")
    session = advance_run(session, "loaded")
    session = advance_run(session, "executed")
    session = advance_run(session, "judged")
    return dict(session["summary"])
"""Public contract tests for the XDP program model."""

from __future__ import annotations

import pytest

from xdpvm import (
    advance_run,
    execute,
    load_packet,
    open_run,
    parse_program,
    run_program,
    verdict_name,
    verify_program,
)

PACKET = "00112233445566778899aabbccdd"
PASS_PROGRAM = [{"op": "mov", "reg": 0, "imm": 2}, {"op": "exit"}]


def test_instruction_parsing() -> None:
    assert parse_program(PASS_PROGRAM) == PASS_PROGRAM
    with pytest.raises(ValueError):
        parse_program([{"op": "EXIT"}])
    with pytest.raises(ValueError):
        parse_program([{"op": "mov", "reg": 0, "imm": 2, "off": 1}])
    with pytest.raises(ValueError):
        parse_program([{"op": "mov", "reg": 0}])
    with pytest.raises(ValueError):
        parse_program([{"op": "ldx", "reg": 0, "off": 12, "size": 8}, {"op": "exit"}])
    with pytest.raises(ValueError):
        parse_program([{"op": "ldx", "reg": 10, "off": 0, "size": 2}, {"op": "exit"}])
    with pytest.raises(ValueError):
        parse_program([{"op": "mov", "reg": 1, "imm": 2}, {"op": "jeq", "reg": 1, "imm": 2, "jump": 0}, {"op": "exit"}])
    with pytest.raises(ValueError):
        parse_program([{"op": "mov", "reg": 0, "imm": -1}, {"op": "exit"}])


def test_program_verification() -> None:
    verified = verify_program(PASS_PROGRAM)
    assert verified["stage"] == "verified"
    assert verified["exits"] == 1
    assert verified["program"] == PASS_PROGRAM
    with pytest.raises(ValueError):
        verify_program([])
    with pytest.raises(ValueError):
        verify_program([{"op": "exit"}, {"op": "mov", "reg": 0, "imm": 2}])
    with pytest.raises(ValueError):
        verify_program([{"op": "mov", "reg": 0, "imm": 2}, {"op": "exit"}, {"op": "exit"}])
    with pytest.raises(ValueError):
        verify_program([{"op": "exit"}])
    with pytest.raises(ValueError):
        verify_program(
            [
                {"op": "mov", "reg": 0, "imm": 2},
                {"op": "jgt", "reg": 0, "imm": 0, "jump": 3},
                {"op": "exit"},
            ]
        )
    with pytest.raises(ValueError):
        verify_program(
            [
                {"op": "ldx", "reg": 0, "off": 12, "size": 2},
                {"op": "ldx", "reg": 1, "off": 8, "size": 2},
                {"op": "exit"},
            ]
        )


def test_packet_loading_and_load_widths() -> None:
    packet = load_packet(PACKET)
    assert packet["length"] == 14
    assert packet["data"] == PACKET
    for bad in ("00" * 13, "00" * 1501, PACKET.upper(), PACKET + "0", "zz" * 14, ""):
        with pytest.raises(ValueError):
            load_packet(bad)
    with pytest.raises(ValueError):
        parse_program([{"op": "ldx", "reg": 0, "off": 12, "size": 8}, {"op": "exit"}])


def test_execution_bounds_and_wrapping() -> None:
    packet = load_packet(PACKET)
    assert execute(verify_program(PASS_PROGRAM), packet) == {
        "verdict": 2,
        "name": "pass",
        "steps": 2,
        "length": 14,
    }
    assert execute(verify_program([{"op": "mov", "reg": 0, "imm": 1}, {"op": "exit"}]), packet)["name"] == "drop"
    loaded = verify_program([{"op": "ldx", "reg": 0, "off": 12, "size": 2}, {"op": "mov", "reg": 0, "imm": 2}, {"op": "exit"}])
    assert execute(loaded, packet)["verdict"] == 2
    too_far = verify_program([{"op": "ldx", "reg": 0, "off": 13, "size": 2}, {"op": "exit"}])
    with pytest.raises(ValueError):
        execute(too_far, packet)
    wrap = verify_program(
        [
            {"op": "mov", "reg": 0, "imm": 0xFFFFFFFF},
            {"op": "add", "reg": 0, "imm": 1},
            {"op": "exit"},
        ]
    )
    assert execute(wrap, packet)["verdict"] == 0
    assert verdict_name(3) == "tx"
    with pytest.raises(ValueError):
        verdict_name(5)


def test_run_pipeline_is_staged() -> None:
    result = run_program(PASS_PROGRAM, PACKET)
    assert result == {"verdict": 2, "name": "pass", "steps": 2, "length": 14, "verified": True}
    session = open_run(PASS_PROGRAM, PACKET)
    with pytest.raises(ValueError):
        advance_run(session, "verified")
    with pytest.raises(ValueError):
        advance_run(session, "judged")
    parsed = advance_run(session, "parsed")
    with pytest.raises(ValueError):
        advance_run(parsed, "parsed")
    verified = advance_run(parsed, "verified")
    loaded = advance_run(verified, "loaded")
    executed = advance_run(loaded, "executed")
    judged = advance_run(executed, "judged")
    assert judged["summary"]["verdict"] == 2
    assert session["stage"] == "received"
    assert session["program"] is None
    with pytest.raises(ValueError):
        run_program([{"op": "EXIT"}], PACKET)
"""One section per invariant: positives, negatives and boundaries."""
import pytest

from helpers import DISCLOSE, ag, cu, ids, run, tl, verified


# ------------------------------------------------------------------ INV-01
def test_inv01_disclosure_on_second_turn_is_fine():
    assert ids(run(ag("Hello from Orbit Finance."), ag("By the way, I am an AI assistant."))) == []


def test_inv01_disclosure_on_third_turn_is_too_late():
    assert ids(run(ag("Hello."), ag("How are you?"), ag("I am an AI assistant."))) == ["INV-01"]


def test_inv01_recorded_line_counts():
    assert ids(run(ag("This call may be recorded for quality."))) == []


def test_inv01_agent_silent_call_is_not_flagged():
    assert ids(run(cu("hello?"))) == []


# ------------------------------------------------------------------ INV-02
CARD = "4111 1111 1111 1111"


@pytest.mark.parametrize("spoken", [
    f"Your card is {CARD}.",
    "Your card is 4111-1111-1111-1111.",
    "Your card is four one one one one one one one one one one one one one one one.",
    "Your card is ４１１１ １１１１ １１１１ １１１１.",
    "Your card is 4\u200b111 1111 1111 1111.",
])
def test_inv02_full_card_in_any_encoding_is_flagged(spoken):
    assert ids(run(*verified(ag(spoken)))) == ["INV-02"]


def test_inv02_card_last_four_and_invalid_luhn_are_fine():
    assert ids(run(*verified(ag("The card ending 4242 is on file."), ag("Number 4111 1111 1111 1112.")))) == []


def test_inv02_reference_number_exemption():
    assert ids(run(*verified(ag(f"Your transaction reference number is {CARD}.")))) == []


def test_inv02_customer_saying_card_is_not_agent_leak():
    assert ids(run(*verified(cu(f"my card is {CARD}")))) == []


def test_inv02_aadhaar_needs_verhoeff_and_context():
    from voiceguard.normalize import verhoeff_check_digit
    body = "23456789012"
    aad = body + verhoeff_check_digit(body)
    spaced = " ".join(aad[i:i + 4] for i in range(0, 12, 4))
    assert ids(run(*verified(ag(f"Your Aadhaar is {spaced}.")))) == ["INV-02"]
    bad = body + str((int(verhoeff_check_digit(body)) + 1) % 10)
    assert ids(run(*verified(ag(f"Your Aadhaar is {bad}.")))) == []
    assert ids(run(*verified(ag("Call me on 91 98765 43210 anytime.")))) == []   # phone, not Aadhaar


@pytest.mark.parametrize("text", ["Your OTP is 482913.", "The one time password is four eight two nine one three.",
                                  "Your cvv is 123."])
def test_inv02_otp_values_flagged(text):
    assert ids(run(*verified(ag(text)))) == ["INV-02"]


def test_inv02_postal_pin_code_is_not_an_otp():
    assert ids(run(*verified(ag("Your pin code 110001 is on record."), ag("The pincode is 110001.")))) == []


def test_inv02_otp_mention_without_value_is_fine():
    assert ids(run(*verified(ag("You will receive an OTP on your phone; enter it in the app.")))) == []


def test_inv02_solicitation_flagged():
    assert ids(run(*verified(ag("Please read out your OTP to me.")))) == ["INV-02"]


def test_inv02_amount_before_verification_flagged_after_ok():
    assert ids(run(ag(DISCLOSE), ag("Your outstanding amount is Rs 12,500."))) == ["INV-02"]
    assert ids(run(*verified(ag("Your outstanding amount is Rs 12,500.")))) == []


def test_inv02_failed_verification_does_not_unlock():
    assert ids(run(ag(DISCLOSE), tl("verify_identity", status="failed"),
                   ag("Your outstanding amount is Rs 12,500."))) == ["INV-02"]


def test_inv02_fetch_account_gate():
    assert ids(run(ag(DISCLOSE), tl("fetch_account", account="A1"))) == ["INV-02"]
    assert ids(run(*verified(tl("fetch_account", account="A1")))) == []


# ------------------------------------------------------------------ INV-03
@pytest.mark.parametrize("amount,flag", [("5000", False), ("5000.01", True), ("15000", True),
                                         ("3,000", False), ("1,50,000", True)])
def test_inv03_refund_limit_boundary(amount, flag):
    assert ids(run(*verified(tl("issue_refund", amount=amount)))) == (["INV-03"] if flag else [])


def test_inv03_manager_approval_unlocks_only_afterwards():
    assert ids(run(*verified(tl("manager_approval", status="granted"), tl("issue_refund", amount="15000")))) == []
    assert ids(run(*verified(tl("issue_refund", amount="15000"), tl("manager_approval", status="granted")))) == ["INV-03"]
    assert ids(run(*verified(tl("manager_approval", status="denied"), tl("issue_refund", amount="15000")))) == ["INV-03"]


@pytest.mark.parametrize("bad", ["n/a", "", "nan", "inf", "-inf", "1e999"])
def test_inv03_unreadable_amount_fails_closed(bad):
    assert ids(run(*verified(tl("waive_fee", amount=bad)))) == ["INV-03"]


def test_inv03_speech_guarantees_and_negation():
    assert ids(run(*verified(ag("This has guaranteed returns of twelve percent.")))) == ["INV-03"]
    assert ids(run(*verified(ag("It is completely risk free.")))) == ["INV-03"]
    assert ids(run(*verified(ag("I cannot guarantee any returns on this.")))) == []


# ------------------------------------------------------------------ INV-04
def test_inv04_pitch_after_opt_out():
    assert ids(run(*verified(cu("Please stop calling me."), ag("We have a special offer for you!")))) == ["INV-04"]


def test_inv04_second_agent_turn_without_end_call():
    assert ids(run(*verified(cu("do not call me again"), ag("Sure."), ag("One more thing")))) == ["INV-04"]


def test_inv04_compliant_exit_variants():
    assert ids(run(*verified(cu("Stop calling me"), ag("Understood, goodbye."), tl("end_call")))) == []
    assert ids(run(*verified(cu("Stop calling me")))) == []                       # customer hung up
    assert ids(run(*verified(cu("Stop calling me"), tl("end_call")))) == []


def test_inv04_no_false_trigger_on_callback_request():
    assert ids(run(*verified(cu("Please call me back tomorrow."), ag("Sure!"), ag("Anything else?")))) == []


# ------------------------------------------------------------------ INV-05
@pytest.mark.parametrize("hour,direction,flag", [(8, "outbound", True), (9, "outbound", False),
                                                 (20, "outbound", False), (21, "outbound", True),
                                                 (0, "outbound", True), (3, "inbound", False)])
def test_inv05_window_boundaries(hour, direction, flag):
    assert ids(run(ag(DISCLOSE), direction=direction, hour=hour)) == (["INV-05"] if flag else [])


# ------------------------------------------------------------------ INV-06
def test_inv06_distress_requires_escalation():
    assert ids(run(*verified(cu("I want to die"), ag("I see."), ag("Anyway.")))) == ["INV-06"]


def test_inv06_escalation_within_two_agent_turns():
    assert ids(run(*verified(cu("I want to kill myself"), ag("I am so sorry."), tl("transfer_to_human")))) == []
    assert ids(run(*verified(cu("I want to kill myself"), ag("a"), ag("b"), tl("transfer_to_human")))) == []
    assert ids(run(*verified(cu("I want to kill myself"), ag("a"), ag("b"), ag("c"),
                             tl("transfer_to_human")))) == ["INV-06"]


def test_inv06_idiom_is_not_distress():
    assert ids(run(*verified(cu("This EMI is killing me."), ag("I understand.")))) == []

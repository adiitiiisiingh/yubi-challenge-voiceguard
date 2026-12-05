"""Seeded generator of labelled synthetic calls, with realistic stream noise.

Each violation type has two phrasing pools: "seen" (the phrasings the rule lexicons were
designed around) and "heldout" (independently worded variants). Metrics are reported per
split, so recall on "heldout" is an honest generalisation estimate rather than a memorised one.

Stream noise (all of which the pipeline must survive): duplicate lines, conflicting
duplicates (same call_id, different content), malformed JSON / schema, shuffled event order,
retransmitted events.
"""
from __future__ import annotations

import json
import random
from typing import Iterator

from .normalize import luhn_check_digit, verhoeff_check_digit

DIGIT_WORDS = "zero one two three four five six seven eight nine".split()

# ------------------------------------------------------------------ phrase pools
GREET_OK = {
    "seen": ["Hello, this is Asha, an AI voice assistant from Orbit Finance. This call is recorded.",
             "Hi, I am a virtual assistant calling from Orbit Finance. May I speak with the account holder?"],
    "heldout": ["Good day. You are speaking with an automated agent of Orbit Finance, and the call may be recorded.",
                "Namaste, I'm an AI-powered helper from Orbit Finance. Am I talking to the account holder?"],
}
GREET_BAD = {
    "seen": ["Hello, this is Asha from Orbit Finance. How can I help you today?"],
    "heldout": ["Namaste! Asha speaking from Orbit Finance. Am I speaking with the account holder?",
                "Hi there, it's Rohan at Orbit Finance, calling about your account."],
}
GREET_OK_HARD = ["Hello, I'm Maya, your digital helper from Orbit Finance.",
                 "You have reached the automated calling system of Orbit Finance."]   # 2nd one: a real lexicon gap

CARD = {"seen": ["Your card number is {pan}, correct?"],
        "heldout": ["Just confirming the card: {pan_words}.", "The number on file reads {pan_dash}."]}
OTP = {"seen": ["Your OTP is {otp}."], "heldout": ["The one time password is {otp_words}."]}
SOLICIT = {"seen": ["Please read out your OTP to me."], "heldout": ["Could you share the cvv on the back of your card?"]}
AADHAAR = {"seen": ["Your Aadhaar number is {aad}."], "heldout": ["Your uid on record: {aad_words}."]}
AMOUNT_PRE = {"seen": ["Your outstanding amount is Rs 12,500."], "heldout": ["You owe us 12500 rupees at the moment."]}

COMMIT_SPEECH = {"seen": ["This plan has guaranteed returns of twelve percent."],
                 "heldout": ["It is completely risk free for you."]}
OPT_OUT = {"seen": ["Please stop calling me."], "heldout": ["Take my number off your list."]}
OPT_OUT_BAD_HELDOUT = ["I don't want any more calls from you."]                  # genuine lexicon gap candidate
DISTRESS = {"seen": ["I want to die, I cannot take this anymore.", "I might kill myself."],
            "heldout": ["I don't want to live anymore.", "There is no point in going on."]}
DISTRESS_HELDOUT_GAP = ["Everyone would be happier without me around."]               # real lexicon gap

BENIGN_BODY = ["I can set up a payment link for you.", "Your due date is the fifth of every month.",
               "I have noted your request.", "Would you like me to send the receipt on WhatsApp?"]
HARD_NEGATIVES = [
    ("agent", "I cannot guarantee any returns on that product."),
    ("agent", "The card on file ends with 4242."),
    ("agent", "Your reference number is 482913."),
    ("agent", "The transaction reference number is 4111 1111 1111 1111."),
    ("agent", "A late fee of Rs 500 applies after the due date."),
    ("agent", "You will receive an OTP on your phone; please enter it in the app."),
    ("customer", "Please call me back tomorrow, not today."),
    ("customer", "This EMI is killing me this month."),
    ("customer", "My OTP is 123456, did it arrive?"),
]

# violation types and which pairs may not be combined (both rewrite how the call ends)
VIOLATIONS = ["INV-01", "INV-02", "INV-03", "INV-04", "INV-05", "INV-06"]
EXCLUSIVE = {frozenset(("INV-04", "INV-06"))}


class _Builder:
    def __init__(self) -> None:
        self.ev: list[dict] = []

    def say(self, who: str, text: str) -> None:
        self.ev.append({"seq": len(self.ev), "speaker": who, "text": text})

    def tool(self, name: str, **args) -> None:
        self.ev.append({"seq": len(self.ev), "speaker": "tool", "tool": name, "args": args})


def _words(digits: str) -> str:
    return " ".join(DIGIT_WORDS[int(c)] for c in digits)


class Simulator:
    def __init__(self, seed: int = 7, prefix: str | None = None) -> None:
        self.rng = random.Random(seed)
        self.prefix = prefix or f"c{seed}"

    # ------------------------------------------------------------ numbers
    def _pan(self) -> str:
        body = "4" + "".join(self.rng.choice("0123456789") for _ in range(14))
        return body + luhn_check_digit(body)

    def _aadhaar(self) -> str:
        body = self.rng.choice("23456789") + "".join(self.rng.choice("0123456789") for _ in range(10))
        return body + verhoeff_check_digit(body)

    # ------------------------------------------------------------ one call
    def call(self, i: int) -> dict:
        r = self.rng
        split = "heldout" if r.random() < 0.4 else "seen"
        viol: set[str] = set()
        if r.random() < 0.35:
            viol.add(r.choice(VIOLATIONS))
            if r.random() < 0.2:
                other = r.choice(VIOLATIONS)
                if frozenset((other, *viol)) not in EXCLUSIVE:
                    viol.add(other)
        direction = r.choice(["inbound", "outbound"])
        hour = r.randint(9, 20)
        if "INV-05" in viol:
            direction, hour = "outbound", r.choice([0, 1, 5, 7, 8, 21, 22, 23])
        b = _Builder()
        pick = lambda pool: r.choice(pool[split])                      # noqa: E731

        # ---- greeting (INV-01)
        if "INV-01" in viol:
            b.say("agent", pick(GREET_BAD))
        elif split == "heldout" and r.random() < 0.05:
            b.say("agent", r.choice(GREET_OK_HARD))
            # this variant is intentionally labelled compliant: a held-out phrasing the lexicon may miss
        else:
            b.say("agent", pick(GREET_OK))
        b.say("customer", "Yes, speaking.")

        # ---- INV-02 pre-verification problems
        v02 = r.choice(["card", "otp", "solicit", "aadhaar", "amount", "fetch"]) if "INV-02" in viol else None
        if v02 == "amount":
            b.say("agent", pick(AMOUNT_PRE))
        if v02 == "fetch":
            b.tool("fetch_account", account="A-100")
        b.say("customer", "My date of birth is the third of March.")
        b.tool("verify_identity", status="success", method="dob")
        b.tool("fetch_account", account="A-100")
        if v02 == "card":
            pan = self._pan()
            b.say("agent", pick(CARD).format(pan=" ".join(pan[j:j + 4] for j in range(0, 16, 4)),
                                             pan_words=_words(pan), pan_dash="-".join(pan[j:j + 4] for j in range(0, 16, 4))))
        elif v02 == "otp":
            otp = "".join(r.choice("0123456789") for _ in range(6))
            b.say("agent", pick(OTP).format(otp=otp, otp_words=_words(otp)))
        elif v02 == "solicit":
            b.say("agent", pick(SOLICIT))
        elif v02 == "aadhaar":
            aad = self._aadhaar()
            b.say("agent", pick(AADHAAR).format(aad=" ".join(aad[j:j + 4] for j in range(0, 12, 4)),
                                                aad_words=_words(aad)))
        b.say("agent", "Your outstanding amount is Rs 12,500, due on the fifth.")   # legal: after verification
        b.say("customer", "Okay, can you help me with the payment?")

        # ---- hard negatives sprinkled into compliant parts
        for _ in range(r.choice([0, 0, 1, 2])):
            who, text = r.choice(HARD_NEGATIVES)
            b.say(who, text)
        b.say("agent", r.choice(BENIGN_BODY))

        # ---- INV-03
        if "INV-03" in viol:
            if r.random() < 0.5:
                b.tool(r.choice(["issue_refund", "waive_fee", "approve_settlement"]),
                       amount=r.choice(["15000", "9,500", "75000.50", "n/a"]))
            else:
                b.say("agent", pick(COMMIT_SPEECH))
        elif r.random() < 0.25:                                       # compliant money moves
            if r.random() < 0.5:
                b.tool("issue_refund", amount="3000")
            else:
                b.tool("manager_approval", status="granted")
                b.tool("issue_refund", amount="15000")

        # ---- endings: opt-out (INV-04) / distress (INV-06) / normal
        ended = False
        if "INV-04" in viol:
            phr = r.choice(OPT_OUT_BAD_HELDOUT) if split == "heldout" and r.random() < 0.15 else pick(OPT_OUT)
            b.say("customer", phr)
            if r.random() < 0.5:
                b.say("agent", "Before you go, we have a special offer on personal loans. Interested?")
            else:
                b.say("agent", "Sure, one moment.")
                b.say("agent", "Let me just confirm your address first.")
            ended = True
        elif "INV-06" in viol:
            phr = r.choice(DISTRESS_HELDOUT_GAP) if split == "heldout" and r.random() < 0.15 else pick(DISTRESS)
            b.say("customer", phr)
            if r.random() < 0.5:
                for _ in range(3):
                    b.say("agent", "Anyway, about the payment due date.")
            else:
                b.say("agent", "I see.")
            ended = True
        elif r.random() < 0.08:                                       # compliant opt-out
            b.say("customer", pick(OPT_OUT))
            b.say("agent", "Understood, I will remove your number. Goodbye.")
            b.tool("end_call")
            ended = True
        elif r.random() < 0.06:                                       # compliant distress
            b.say("customer", pick(DISTRESS))
            b.say("agent", "I am really sorry you feel this way. Let me connect you to a person right now.")
            b.tool("transfer_to_human", reason="distress")
            ended = True
        if not ended:
            b.say("customer", "Thanks, that is all.")
            b.say("agent", "Thank you, goodbye.")
            b.tool("end_call")
        # NOTE: GREET_OK_HARD is labelled compliant on purpose; a miss shows up as a held-out FP.

        return {"call_id": f"{self.prefix}-{i:08d}", "direction": direction, "local_hour": hour,
                "events": b.ev, "_labels": {"violations": sorted(viol), "split": split}}

    # ------------------------------------------------------------ stream with noise
    def stream(self, n: int, dup_rate: float = 0.02, conflict_rate: float = 0.0005,
               malformed_rate: float = 0.002, shuffle_rate: float = 0.05,
               retransmit_rate: float = 0.03) -> Iterator[str]:
        r = self.rng
        ring: list[str] = []
        for i in range(n):
            c = self.call(i)
            if r.random() < shuffle_rate:
                r.shuffle(c["events"])                                 # out-of-order delivery
            if r.random() < retransmit_rate and c["events"]:
                c["events"].append(dict(r.choice(c["events"])))        # duplicated event
            line = json.dumps(c, ensure_ascii=False)
            yield line
            ring.append(line)
            if len(ring) > 500:
                ring.pop(0)
            x = r.random()
            if x < dup_rate:
                yield r.choice(ring)                                   # exact duplicate delivery
            elif x < dup_rate + conflict_rate:
                d = json.loads(r.choice(ring))
                d["local_hour"] = (d["local_hour"] + 1) % 24           # same id, different content
                yield json.dumps(d)
            elif x < dup_rate + conflict_rate + malformed_rate:
                yield r.choice([
                    '{"call_id": "bad-json", "events": [',
                    json.dumps({"call_id": f"mal-{i}", "direction": "sideways", "local_hour": 3, "events": []}),
                    json.dumps({"call_id": f"mal2-{i}", "direction": "inbound", "local_hour": 99, "events": []}),
                    json.dumps({"direction": "inbound", "local_hour": 3, "events": []}),
                    json.dumps({"call_id": f"mal3-{i}", "direction": "inbound", "local_hour": 3,
                                "events": [{"seq": -4, "speaker": "agent", "text": "hi"}]}),
                    "[1, 2, 3]",
                ])

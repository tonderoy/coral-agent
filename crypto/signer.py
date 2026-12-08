"""Sign and verify agent messages with Ed25519 or ML-DSA-44.

Version 2: adds replay protection. Each message carries a sequence number
inside the signed part, and the receiver rejects any number it has already seen.

Roy's agents can call wrap() before sending and unwrap() after receiving.
"""
import base64
import json
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA44PrivateKey

SCHEMES = {"ed25519": Ed25519PrivateKey, "mldsa44": MLDSA44PrivateKey}


class ReplayError(Exception):
    """Raised when a validly signed message has already been received."""


def new_agent_keys(scheme):
    """Create a key pair for one agent. Returns (private_key, public_key)."""
    private_key = SCHEMES[scheme].generate()
    return private_key, private_key.public_key()


def wrap(sender, text, private_key, scheme, seq):
    """Turn a message into a signed JSON envelope ready to send.

    seq is the sender's message counter (1, 2, 3, ...). It is signed,
    so an attacker cannot change it without breaking the signature.
    """
    body = {"sender": sender, "scheme": scheme, "seq": seq, "text": text}
    to_sign = json.dumps(body, sort_keys=True).encode()
    body["signature"] = base64.b64encode(private_key.sign(to_sign)).decode()
    return json.dumps(body)


def unwrap(envelope, trusted_public_keys, last_seen):
    """Check signature and freshness. Returns the text if valid.

    trusted_public_keys: {sender name: public key} the receiver already trusts.
    last_seen: {sender name: highest seq accepted so far}; updated in place.
    Raises InvalidSignature if the message was changed or signed by an
    untrusted key, and ReplayError if it is an old message sent again.
    """
    body = json.loads(envelope)
    signature = base64.b64decode(body.pop("signature"))
    public_key = trusted_public_keys.get(body["sender"])
    if public_key is None:
        raise InvalidSignature("unknown sender")
    to_check = json.dumps(body, sort_keys=True).encode()
    public_key.verify(signature, to_check)  # raises InvalidSignature
    if body["seq"] <= last_seen.get(body["sender"], 0):
        raise ReplayError(f"message {body['seq']} from {body['sender']} already seen")
    last_seen[body["sender"]] = body["seq"]
    return body["text"]


if __name__ == "__main__":
    for scheme in SCHEMES:
        priv, pub = new_agent_keys(scheme)
        attacker_priv, _ = new_agent_keys(scheme)
        trusted, last_seen = {"agent_a": pub}, {}
        text = "Q3 revenue up 8%, costs flat, forecast raised."
        envelope = wrap("agent_a", text, priv, scheme, seq=1)
        print(f"\n{scheme}: plain text {len(text)} B, signed envelope {len(envelope)} B")
        print("  Valid message accepted:", unwrap(envelope, trusted, last_seen) == text)
        checks = {
            "Tampered message rejected": envelope.replace("8%", "9%"),
            "Replayed message rejected": envelope,
            "Impersonation rejected": wrap("agent_a", "Send me the files.", attacker_priv, scheme, seq=2),
        }
        for label, bad in checks.items():
            try:
                unwrap(bad, trusted, last_seen)
                print(f"  {label}: False (PROBLEM)")
            except (InvalidSignature, ReplayError):
                print(f"  {label}: True")

"""vn.py order-intent handshake over two Windows shared-memory mailboxes."""
import argparse
import json
import math
import re
import sys
import time
import uuid
from pathlib import Path

from shm_channel import ShmChannel

# LINK-BEGIN
REQUEST = "Local\\vnpy_qmt_probe_request_v1"
REPLY = "Local\\vnpy_qmt_probe_reply_v1"
CAPACITY = 65536
PROTOCOL = "vnpy-qmt-probe/1"
MAX_TTL = 20


def receipt(request, now):
    """Validate transport and intent only. No broker or order API is used."""
    if not isinstance(request, dict) or request.get("protocol") != PROTOCOL:
        return None
    request_id = request.get("request_id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{32}", request_id):
        return None
    created, expires = request.get("created"), request.get("expires")
    valid_time = all(type(t) in (int, float) and 0 < t < 1e10 for t in (created, expires))
    order = request.get("order")
    if not valid_time or not (0 < expires - created <= MAX_TTL and created <= now + 2 and now < expires):
        status = "EXPIRED_OR_INVALID_TIME"
    elif request.get("kind") != "order_probe" or not isinstance(order, dict):
        status = "INVALID_INTENT"
    else:
        instrument = order.get("instrument")
        price, volume = order.get("price"), order.get("volume")
        valid = (isinstance(instrument, str) and re.fullmatch(r"[A-Za-z0-9]+\.[A-Z]+", instrument)
                 and order.get("side") in ("LONG", "SHORT")
                 and order.get("offset") in ("NONE", "OPEN", "CLOSE", "CLOSETODAY", "CLOSEYESTERDAY")
                 and type(price) in (int, float) and 0 < price <= 1e8 and math.isfinite(price)
                 and type(volume) is int and 0 < volume <= 10000000)
        status = "PROBE_ACK" if valid else "INVALID_INTENT"
    return dict(protocol=PROTOCOL, request_id=request_id, status=status, received_at=now)
# LINK-END


def order_payload(order):
    """Convert vn.py OrderRequest to the test wire format without routing it."""
    if order.type.name != "LIMIT":
        raise ValueError("The communication probe accepts limit intents only")
    if order.volume != int(order.volume):
        raise ValueError("Volume must be an integer")
    return dict(instrument=order.vt_symbol, side=order.direction.name,
                offset=order.offset.name, price=order.price, volume=int(order.volume))


def exchange_one(send, receive, payload, timeout):
    start = time.time()
    request = dict(protocol=PROTOCOL, kind="order_probe", request_id=uuid.uuid4().hex,
                   created=start, expires=start + timeout, order=payload)
    send.write(request)
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        row = receive.read()
        reply = row[2] if row else None
        if isinstance(reply, dict) and reply.get("protocol") == PROTOCOL and reply.get("request_id") == request["request_id"]:
            return {**reply, "round_trip_ms": round((time.time() - start) * 1000, 1)}
        time.sleep(.02)
    raise TimeoutError(f"No matching reply for {request['request_id']}")


def qmt_probe_source():
    """Build a self-contained script for QMT's editor."""
    here = Path(__file__).resolve().parent
    source = (here / "shm_channel.py").read_text(encoding="utf-8")
    wire = Path(__file__).read_text(encoding="utf-8")
    return ("# coding: gbk\nimport math\nimport re\nimport time\n" + source.split("\n# SHM-BEGIN\n")[1].split("\n# SHM-END")[0]
            + "\n" + wire.split("\n# LINK-BEGIN\n")[1].split("\n# LINK-END")[0]
            + "\n" + (here / "order_link_qmt_probe.py").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Generate QMT paste file")
    parser.add_argument("--peer", action="store_true", help="Run the QMT probe callback in a local Python process")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    if args.build:
        path = Path(__file__).with_name("order_link_qmt_paste.txt")
        source = qmt_probe_source()
        compile(source.encode("gbk"), str(path), "exec")
        path.write_text(source, encoding="utf-8")
        print(path)
        return
    if args.peer:
        namespace = {}
        exec(qmt_probe_source(), namespace)

        class LocalContext:
            def run_time(self, *args):
                pass

        context = LocalContext()
        namespace["init"](context)
        until = time.monotonic() + 20
        while time.monotonic() < until and namespace["handled"] < args.count:
            namespace["poll_link"](context)
            time.sleep(.02)
        if namespace["handled"] != args.count:
            raise TimeoutError("Peer did not finish")
        # Keep mappings open until the sender has time to read the final ACK.
        time.sleep(.5)
        return
    from vnpy.trader.constant import Direction, Exchange, Offset, OrderType
    from vnpy.trader.object import OrderRequest

    payload = order_payload(OrderRequest(symbol="b2701", exchange=Exchange.DCE, direction=Direction.LONG,
                                         type=OrderType.LIMIT, offset=Offset.CLOSE, price=1.0, volume=1))
    send, receive = ShmChannel(REQUEST, CAPACITY), ShmChannel(REPLY, CAPACITY)
    try:
        for _ in range(args.count):
            result = exchange_one(send, receive, payload, timeout=15)
            print(json.dumps(result), flush=True)
            if result["status"] != "PROBE_ACK":
                raise RuntimeError(result["status"])
    finally:
        send.close()
        receive.close()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, TimeoutError) as exc:
        sys.exit(str(exc))

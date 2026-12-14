# Globals below are prepended by order_link.py --build.
# ruff: noqa: F821, N803
request_box = reply_box = None
handled = 0
next_poll = 0.0


def init(ContextInfo):
    global request_box, reply_box, handled, next_poll
    handled, next_poll = 0, 0.0
    try:
        request_box = ShmChannel(REQUEST, CAPACITY)
        reply_box = ShmChannel(REPLY, CAPACITY)
    except Exception as exc:
        print("[ORDER_LINK] OPEN_FAILED", type(exc).__name__, str(exc))
        return
    print("[ORDER_LINK] READY", PROTOCOL, "protocol probe only")
    try:
        ContextInfo.run_time("poll_link", "1nSecond", "2020-01-01 00:00:00", "SH")
    except Exception as exc:
        print("[ORDER_LINK] TIMER_FAILED", str(exc), "using handlebar")
    poll_link(ContextInfo)


def poll_link(ContextInfo):
    global handled, next_poll
    if request_box is None or reply_box is None:
        return
    now = time.time()
    if now < next_poll:
        return
    next_poll = now + .02
    try:
        row = request_box.read_new()
        if row is None:
            return
        response = receipt(row[2], now)
        if response is not None:
            reply_box.write(response)
            handled += 1
            print("[ORDER_LINK]", response["status"], response["request_id"])
    except Exception as exc:
        print("[ORDER_LINK] READ_FAILED", type(exc).__name__, str(exc))


def handlebar(ContextInfo):
    if ContextInfo.is_last_bar():
        poll_link(ContextInfo)

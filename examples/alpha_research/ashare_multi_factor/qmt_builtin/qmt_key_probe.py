# coding: utf-8
# ruff: noqa: UP009, UP031, F821  （save_py_key、get_py_key 由 QMT 注入）
"""
大 QMT 检测：QMT 自带的服务器键值存储 save_py_key / get_py_key 能不能用，重启后读不读得回来

用来判断组合回撤的状态能不能存在 QMT 里，重启后自动接上。函数说明见 QMT 安装目录的 config/fun.xml。
新建一个 Python 策略（不要粘到正在跑的策略里），Python 版本选 3.12，粘贴本文件，主图 000300.SH、周期 1 日，点运行；
停止后再点一次运行：第二次能读到第一次存的时间，才算重启后还在。
只打印，不下单，不读写本地文件，不用资金账号。只存一个测试用的键，不碰策略状态，正在跑的策略不用停。
"""

import time

TAG = "[key_probe]"
KEY = "ashare20w_key_probe"


def show(name, fn):
    t0 = time.time()
    try:
        value = fn()
        print("%s %s：%s（%.3f 秒）" % (TAG, name, repr(value)[:300], time.time() - t0))
    except Exception as e:
        print("%s %s 出错：%s: %s" % (TAG, name, type(e).__name__, e))


def init(ContextInfo):
    print("%s 开始 %s" % (TAG, time.strftime("%Y-%m-%d %H:%M:%S")))
    show("save_py_key 是否存在", lambda: callable(save_py_key))
    show("get_py_key 是否存在", lambda: callable(get_py_key))
    show("读一个没存过的键", lambda: get_py_key(KEY + "_none"))
    show("上次运行存的值", lambda: get_py_key(KEY))
    value = "%s|-0.0837|20261110|0.9163|1.0000" % time.strftime("%Y%m%d-%H%M%S")
    show("保存 %s" % value, lambda: save_py_key(KEY, value))
    show("马上读回", lambda: get_py_key(KEY))
    print("%s 结束" % TAG)


def handlebar(ContextInfo):
    pass

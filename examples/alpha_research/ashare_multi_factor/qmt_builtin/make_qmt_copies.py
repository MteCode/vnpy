"""
由 UTF-8 源文件生成给 QMT 用的两种副本

- <名>_gbk.py：GBK 编码，用 QMT 的「导入」功能导入
- <名>_paste.py：UTF-8 编码（在任何编辑器里打开都不乱码），首行声明 gbk，打开后全选复制、粘贴进 QMT 策略编辑器。
  QMT 编辑器按 GBK 保存，首行声明与之一致。不要用「导入」导入这个文件

副本里的 ACCOUNT = "" 自动填上本机 ~/.vntrader/qmt_link_setting.json 的 account_id（源文件里不填）。
副本里的 DRY_RUN 一律为 False（实盘下单；源文件里有人改成 True 也会被改回 False）。
副本含资金账号，不进 git（见 .gitignore），每台机器自己生成。

QMT 内置策略不能 import 本地模块，几个文件共用的代码段用标记圈起来，以 BLOCKS 里的源文件为准原样同步：
  SHM-BEGIN/SHM-END    共享内存通道，源 shm_channel.py
  BARS-BEGIN/BARS-END  收盘日线送给外部进程，源 qmt_bars_push.py
（策略本体 ashare20w_qmt.py 不含这两段；qmt_vnpy_agent.py 未完成，暂不生成副本，只同步代码段）

运行：
    python qmt_builtin/make_qmt_copies.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SOURCES = ["ashare20w_qmt.py", "qmt_env_check2.py", "qmt_shm_probe.py", "qmt_download_probe.py", "qmt_deal_probe.py", "qmt_key_probe.py", "futures_intraday_qmt.py"]
SOURCES += ["flatten_stock_qmt.py", "flatten_futures_qmt.py"]
PASTE_NOTE = "# 【复制粘贴用】打开本文件全选复制，粘贴进 QMT 策略编辑器；不要用 QMT「导入」导入本文件\n"
ACCOUNT_SETTING = Path.home() / ".vntrader" / "qmt_link_setting.json"
BLOCKS = {"SHM": "shm_channel.py", "BARS": "qmt_bars_push.py",
          "FUTURES_CORE": "../../futures_intraday/shared_core.py"}
BLOCKS["FLATTEN_CORE"] = "flatten_core.py"


def block_pattern(name: str) -> re.Pattern:
    return re.compile(rf"# {name}-BEGIN\n.*?# {name}-END\n", re.S)


def sync_blocks(name: str, text: str) -> str:
    """把 text 里的共用代码段换成源文件里的（源文件自己不动）"""
    for block, source in BLOCKS.items():
        pattern = block_pattern(block)
        if name == source or not pattern.search(text):
            continue
        code = pattern.search((HERE / source).read_text(encoding="utf-8")).group(0)
        text = pattern.sub(lambda _, code=code: code, text)
    return text


def local_account() -> str:
    """本机资金账号（qmt_link_setting.json 的 account_id），没有返回空"""
    if not ACCOUNT_SETTING.exists():
        return ""
    return str(json.loads(ACCOUNT_SETTING.read_text(encoding="utf-8")).get("account_id", "") or "")


def fill_account(text: str, account: str) -> str:
    """源文件里第一处 ACCOUNT = "" 换成本机账号"""
    if not account:
        return text
    return re.sub(r'^ACCOUNT = ""', f'ACCOUNT = "{account}"', text, count=1, flags=re.M)


def live_trading(text: str) -> str:
    """源文件里第一处 DRY_RUN = True 换成 False"""
    return re.sub(r"^DRY_RUN = True\b", "DRY_RUN = False", text, count=1, flags=re.M)


def make_copies(name: str) -> None:
    src = HERE / name
    text = src.read_text(encoding="utf-8")
    assert text.startswith("# coding: utf-8\n"), f"{name} 首行应为 # coding: utf-8"
    synced = sync_blocks(name, text)
    if synced != text:
        src.write_text(synced, encoding="utf-8")
        text = synced
    # Futures account is selected in QMT's Model Trading UI; never inject the
    # stock account stored by the older A-share strategies.
    account_id = "" if name in {"futures_intraday_qmt.py", "flatten_stock_qmt.py", "flatten_futures_qmt.py"} else local_account()
    gbk_text = live_trading(fill_account(text, account_id)).replace("# coding: utf-8", "# coding: gbk", 1)
    (HERE / f"{src.stem}_gbk.py").write_bytes(gbk_text.encode("gbk"))
    first, rest = gbk_text.split("\n", 1)
    (HERE / f"{src.stem}_paste.py").write_text(first + "\n" + PASTE_NOTE + rest, encoding="utf-8")


def make_new_stock(repair=None):
    """NEW 保持原预算及最低委托，资金账号由模型交易注入。"""
    src = HERE / "ashare20w_qmt.py"
    text = live_trading(src.read_text(encoding="utf8"))
    text = re.sub(r"^MAX_CAPITAL = .*", "MAX_CAPITAL = 200000.0", text, count=1, flags=re.M)
    text = re.sub(r"^MIN_ORDER_VALUE = .*", "MIN_ORDER_VALUE = 10000.0", text, count=1, flags=re.M)
    text = text.replace("当前上限 5 万", "当前上限 20 万").replace("# coding: utf-8", "# coding: gbk", 1)
    if 'ACCOUNT = ""' not in text or 'MAX_CAPITAL = 200000.0' not in text:
        raise ValueError("NEW 参数生成失败")
    stem = "new_stock_20w"
    history_path = HERE.parents[3] / "qmt_archive" / "data" / "new_performance.json"
    if history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf8"))
        if history["account"] != (repair["account"] if repair else local_account()):
            raise ValueError("NEW 收益记录与本机账号不一致")
        text = text.replace("PERF_HISTORY = None", "PERF_HISTORY = " + repr(history), 1)
    if repair:
        text = text.replace("DD_REPAIR = None", "DD_REPAIR = " + repr(repair), 1)
        stem += "_restore"
    (HERE / f"{stem}_gbk.py").write_bytes(text.encode("gbk"))
    first, rest = text.split("\n", 1)
    (HERE / f"{stem}_paste.py").write_text(first+"\n"+PASTE_NOTE+rest, encoding="utf8")


def main() -> None:
    make_new_stock()
    for name in SOURCES:
        make_copies(name)
        print(f"已生成 {name} 的 _gbk.py（导入用）与 _paste.py（复制粘贴用）")
    account = local_account()
    print(f"副本里的资金账号：****{account[-4:]}" if account else f"没有 {ACCOUNT_SETTING}，副本里 ACCOUNT 留空")


if __name__ == "__main__":
    main()

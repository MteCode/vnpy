"""
启动器的订阅池刷新测试

订阅池在添加策略时被固化进 portfolio_strategy_setting.json，之后没有任何
代码路径会更新它，而信号每天重算、排名churn很快。实测订阅池冻结在
2026-09-01 的 top-100：第5个交易日（正好是第一个调仓日）新 top-10 只剩
7只在池内，第24个交易日只剩2只——策略会去买第27/46/50/65/78名，而界面上
稳定显示10只满仓、日志一行告警都没有。

刷新这件事只能在界面起来之前做（引擎打开"组合策略"窗口时才读这个文件，
而界面在增删改策略时又会整体重写它），所以逻辑放在 run_live.py 里，
这里把它的边界情况钉住。

运行：
    pytest test_run_live.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import vnpy.trader.utility as vt_utility                 # noqa: E402

import run_live                                          # noqa: E402


def patch_json(monkeypatch, store: dict) -> dict:
    """把 load_json/save_json 接到内存字典上，不碰真实的 .vntrader 目录"""
    saved: dict = {}

    monkeypatch.setattr(vt_utility, "load_json", lambda name: store.get(name, {}))
    monkeypatch.setattr(vt_utility, "save_json", lambda name, data: saved.update({name: data}))

    return saved


def make_setting(symbols: list[str], class_name: str = "AShareLiveStrategy") -> dict:
    """造一份策略配置"""
    return {
        "portfolio_strategy_setting.json": {
            "ashare20w": {
                "class_name": class_name,
                "vt_symbols": list(symbols),
                "setting": {"max_capital": 200000},
            }
        }
    }


def test_refresh_rewrites_stale_pool(monkeypatch, capsys) -> None:
    """池子过期就按最新信号重写"""
    store = make_setting(["600000.SSE", "600001.SSE"])
    saved = patch_json(monkeypatch, store)

    run_live.refresh_strategy_universe(["600001.SSE", "300999.SZSE"])

    written = saved["portfolio_strategy_setting.json"]["ashare20w"]["vt_symbols"]
    assert written == ["600001.SSE", "300999.SZSE"]
    assert "订阅池刷新" in capsys.readouterr().out


def test_refresh_is_noop_when_unchanged(monkeypatch) -> None:
    """池子已经是最新的就不要白写一遍文件"""
    symbols = ["600000.SSE", "600001.SSE"]
    saved = patch_json(monkeypatch, make_setting(symbols))

    run_live.refresh_strategy_universe(list(symbols))

    assert saved == {}, "没变化不该落盘"


def test_refresh_leaves_other_strategies_alone(monkeypatch) -> None:
    """
    只动本策略的配置

    同一个文件里可能有别的策略实例，它们的合约列表和这个信号无关。
    """
    store = make_setting(["600000.SSE"], class_name="SomeOtherStrategy")
    saved = patch_json(monkeypatch, store)

    run_live.refresh_strategy_universe(["300999.SZSE"])

    assert saved == {}, "别的策略类不该被改"


def test_refresh_handles_missing_file(monkeypatch) -> None:
    """配置文件还不存在时安静退出（首次使用）"""
    saved = patch_json(monkeypatch, {})

    run_live.refresh_strategy_universe(["600000.SSE"])

    assert saved == {}


def test_refresh_reports_what_moved(monkeypatch, capsys) -> None:
    """日志要说清新增和移出的数量，否则刷新本身也是个黑箱"""
    saved = patch_json(monkeypatch, make_setting(["600000.SSE", "600001.SSE", "600002.SSE"]))

    run_live.refresh_strategy_universe(["600000.SSE", "300999.SZSE"])

    out = capsys.readouterr().out
    assert "3 -> 2" in out
    assert "新增1" in out
    assert "移出2" in out
    assert saved, "有变化就该落盘"


def test_file_log_survives_alpha_import(tmp_path, monkeypatch) -> None:
    """
    导入 vnpy.alpha 之后日志仍然要写进文件

    vnpy.alpha.logger 导入时执行 logger.remove()，把 vnpy.trader 加好的
    文件输出删掉了，界面进程从来没写过日志文件。
    """
    from vnpy.trader import logger as trader_logger

    import vnpy.alpha.logger                             # noqa: F401  就是它删的

    probe = tmp_path / "probe.log"
    monkeypatch.setattr(trader_logger, "file_path", probe)

    run_live.restore_file_log()
    trader_logger.logger.bind(gateway_name="TEST").info("落盘探针")
    trader_logger.logger.complete()

    assert "落盘探针" in probe.read_text(encoding="utf-8")

"""Launch the offline vn.py portfolio app or run the same engine headlessly."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cli", action="store_true", help="Run without the main window"
    )
    parser.add_argument("--root", type=Path, help="QH-QMT datadir")
    parser.add_argument("--capital", type=int, nargs="+", default=[50000])
    parser.add_argument("--model", nargs="+", default=["baseline"])
    parser.add_argument("--mult", type=int, choices=[1, 2, 3], nargs="+", default=[1])
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--no-pg", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare full range with old research files",
    )
    args = parser.parse_args()
    if not args.cli:
        if args != parser.parse_args([]):
            parser.error("指定参数运行时请加 --cli，图形模式请在窗口内设置参数")
        from run_vnpy_backtester import main as launch

        launch(portfolio=True)
        return

    from qh_portfolio.replay import OPTIONS, load, replay
    from qh_portfolio.results import export, verify

    if not set(args.model) <= OPTIONS.keys():
        parser.error("可选模型 " + ", ".join(OPTIONS))
    if args.verify and (args.start or args.end):
        parser.error("--verify 仅适用于全区间")
    data = load(args.start, args.end, args.root, args.no_pg)
    for model in args.model:
        for capital in args.capital:
            for mult in args.mult:
                engine, df, stats = replay(data, capital, model, mult)
                folder, _, _ = export(engine, df, stats, args.no_pg)
                print(
                    folder,
                    f"成本 {mult}x 收益 {stats['total_return']:.3f}% "
                    f"最大回撤 {stats['max_ddpercent']:.3f}%",
                )
                if args.verify:
                    print(verify(engine, df, stats, args.no_pg))


if __name__ == "__main__":
    main()

from argparse import ArgumentParser
from pathlib import Path

from application.online_image import prepare_image


def main() -> None:
    parser = ArgumentParser(description="检查工程演示图像的技术质量")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()

    for path in args.images:
        try:
            _, _, quality = prepare_image(path.read_bytes())
        except (OSError, ValueError) as error:
            parser.error(f"{path.name}：{error}")

        status = "通过" if quality["passed"] else "未通过"
        print(f"{path.name}  {quality['width']} × {quality['height']}  {status}")
        for reason in quality["reasons"]:
            print(f"  {reason}")


if __name__ == "__main__":
    main()

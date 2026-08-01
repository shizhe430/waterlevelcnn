# -*- coding: utf-8 -*-
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT_DIR = Path(r"C:\Users\heshizhe\Desktop\cnntry\water_ai_topview\output")
OUT_PATH = OUT_DIR / "esp32p4_iot_model_performance.png"

W, H = 1920, 1080
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def text(draw: ImageDraw.ImageDraw, xy, value: str, size: int, fill: str, bold: bool = False, **kwargs):
    draw.text(xy, value, font=font(size, bold), fill=fill, **kwargs)


def centered(draw: ImageDraw.ImageDraw, xy, value: str, size: int, fill: str, bold: bool = False):
    draw.text(xy, value, font=font(size, bold), fill=fill, anchor="mm", align="center")


def wrapped(draw: ImageDraw.ImageDraw, xy, value: str, size: int, fill: str, max_width: int, bold: bool = False, gap: int = 6):
    fnt = font(size, bold)
    x, y = xy
    lines = []
    for part in value.splitlines():
        line = ""
        for ch in part:
            candidate = line + ch
            if draw.textlength(candidate, font=fnt) <= max_width:
                line = candidate
            else:
                if line:
                    lines.append(line)
                line = ch
        if line:
            lines.append(line)
    for i, item in enumerate(lines):
        draw.text((x, y + i * (size + gap)), item, font=fnt, fill=fill)
    return y + len(lines) * (size + gap)


def pill(draw: ImageDraw.ImageDraw, box, label: str, fill: str, fg: str, size: int = 19, bold: bool = True):
    draw.rounded_rectangle(box, radius=18, fill=fill)
    centered(draw, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), label, size, fg, bold)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bg = "#f5f6ef"
    header = "#e8efe7"
    ink = "#17211b"
    muted = "#617067"
    line = "#d6ddd1"
    card = "#ffffff"
    dark = "#123d34"
    green = "#0f7b55"
    teal = "#1d8491"
    yellow = "#d99c21"
    red = "#c94a36"
    blue = "#2f6ee2"
    gray_box = "#f0f4ee"

    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)

    d.rectangle([0, 0, W, 160], fill=header)
    d.rectangle([0, H - 76, W, H], fill=header)

    text(d, (90, 42), "ESP32-P4 水位识别模型性能迭代", 48, ink, True)
    text(d, (90, 106), "五分类水位状态识别 + 半杯 / 满杯 / 异常停水决策", 25, muted)
    d.rounded_rectangle([1390, 40, 1830, 122], radius=20, fill=dark)
    text(d, (1422, 55), "当前使用模型：ESP-DL", 26, "#ffffff", True)
    text(d, (1422, 92), "MobileNetV3-small w=0.5", 20, "#cde5d9")

    left = (80, 190, 1190, 810)
    right = (1225, 190, 1840, 810)
    bottom = (80, 836, 1840, 996)
    for box in (left, right, bottom):
        d.rounded_rectangle(box, radius=24, fill=card, outline=line, width=2)

    text(d, (left[0] + 36, left[1] + 28), "模型路线对比", 31, ink, True)
    text(d, (left[0] + 36, left[1] + 72), "从高精度教师模型到可部署轻量模型，最终保留泛化能力和实时性", 20, muted)

    table_x = left[0] + 36
    table_y = left[1] + 122
    col_w = [230, 255, 225, 310]
    row_h = 76
    headers = ["模型路线", "定位", "验证表现", "结论"]
    x = table_x
    d.rounded_rectangle([table_x, table_y, left[2] - 36, table_y + 48], radius=13, fill=dark)
    for i, h in enumerate(headers):
        text(d, (x + 16, table_y + 11), h, 18, "#ffffff", True)
        x += col_w[i]

    rows = [
        ("标准 CNN", "轻量基线", "内部 88.07%", "结构简单，但水位边界识别不足"),
        ("MobileNetV1\nFD-MobileNet", "轻量化探索", "内部 97.53%", "速度可用，但不是最终路线"),
        ("MobileNetV2\n教师模型", "高精度教师", "内部 99.4%", "精度高，但模型体积偏大"),
        ("MobileNetV2\n学生模型", "蒸馏尝试", "内部 98.35%", "精度高于基线，但仍偏大"),
        ("MobileNetV3-small\nw=0.5", "最终主线", "外部 75.12%→97%+", "经新数据、损失和增强后泛化提升"),
        ("ESP-DL 当前模型", "ESP32-P4 部署", "内部 >99%\n外部接近 98%", "当前用于端侧实时水位判断"),
    ]
    colors = [red, "#e09025", yellow, teal, green, "#0b6378"]
    for r, row in enumerate(rows):
        y0 = table_y + 54 + r * row_h
        fill = "#fbfcf8" if r % 2 == 0 else "#f3f6f1"
        d.rounded_rectangle([table_x, y0, left[2] - 36, y0 + row_h - 6], radius=11, fill=fill)
        d.rectangle([table_x, y0, table_x + 8, y0 + row_h - 6], fill=colors[r])
        x = table_x
        for i, cell in enumerate(row):
            size = 17 if i != 2 else 18
            bold = i in (0, 2)
            wrapped(d, (x + 16, y0 + 12), cell, size, ink if i != 1 else muted, col_w[i] - 28, bold=bold, gap=3)
            x += col_w[i]

    text(d, (right[0] + 36, right[1] + 28), "当前模型指标", 31, ink, True)
    text(d, (right[0] + 36, right[1] + 72), "waterlevel_v3_qat_act_raw_dom.espdl", 20, muted)

    d.rounded_rectangle([right[0] + 36, right[1] + 118, right[2] - 36, right[1] + 252], radius=20, fill=dark)
    text(d, (right[0] + 66, right[1] + 141), "外部验证集准确率", 23, "#d6efe4")
    text(d, (right[0] + 66, right[1] + 178), "接近 98%", 55, "#ffffff", True)
    text(d, (right[0] + 368, right[1] + 202), "606 / 624", 25, "#cde5d9", True)

    metric_boxes = [
        ("内部测试集", ">99%", "#e7f3ed", green),
        ("类别数", "5 类", "#edf2f7", "#28647a"),
        ("参数量", "175k", "#f8f0df", yellow),
        ("计算量", "16.43M", "#eef3ee", ink),
    ]
    mx, my = right[0] + 36, right[1] + 282
    mw, mh = 258, 94
    for i, (label, value, fill, color) in enumerate(metric_boxes):
        row, col = divmod(i, 2)
        x0 = mx + col * (mw + 26)
        y0 = my + row * (mh + 18)
        d.rounded_rectangle([x0, y0, x0 + mw, y0 + mh], radius=16, fill=fill, outline=line)
        text(d, (x0 + 22, y0 + 14), label, 18, muted)
        text(d, (x0 + 22, y0 + 42), value, 32, color, True)

    text(d, (right[0] + 36, right[1] + 505), "五分类状态与动作", 25, ink, True)
    class_cards = [
        ("0", "无杯", "等待 / 保护", "#e8ece7", muted),
        ("1", "低水位", "空杯 / 少杯\n继续补水", "#e6f2f5", "#1d6d7b"),
        ("2", "半杯", "停止", "#e8f4ed", green),
        ("3", "满杯", "停止", "#fff2d5", yellow),
        ("4", "异常", "停止", "#fde5df", red),
    ]
    cx = right[0] + 36
    cy = right[1] + 548
    cw, ch = 104, 82
    gap = 10
    for i, (cid, name, action, fill, color) in enumerate(class_cards):
        x0 = cx + i * (cw + gap)
        d.rounded_rectangle([x0, cy, x0 + cw, cy + ch], radius=16, fill=fill, outline=line)
        d.ellipse([x0 + 10, cy + 18, x0 + 44, cy + 52], fill=color)
        centered(d, (x0 + 27, cy + 35), cid, 17, "#ffffff", True)
        centered(d, (x0 + 74, cy + 24), name, 18, color, True)
        centered(d, (x0 + 74, cy + 56), action.replace(" / ", "/").replace("\n", " "), 13, ink)

    d.rounded_rectangle([bottom[0], bottom[1], bottom[2], bottom[3]], radius=24, fill="#17211b")
    text(d, (bottom[0] + 44, bottom[1] + 30), "最终结论", 30, "#ffffff", True)
    summary = (
        "MobileNetV2 教师模型提供高精度上限；最终部署选择 MobileNetV3-small w=0.5。"
        "在 175k 参数、16.43M MACC 的规模下，当前 ESP-DL 模型保持内部测试 >99%、外部验证接近 98% 的识别表现。"
    )
    wrapped(d, (bottom[0] + 44, bottom[1] + 82), summary, 24, "#dfe8dd", 1670, gap=8)

    text(d, (90, 1030), "数据来源：项目训练日志、外部验证集评测与 ESP-DL 部署模型评测。", 18, muted)
    text(d, (1580, 1030), "water_ai_topview · 2026", 18, muted)

    img.save(OUT_PATH, quality=95)
    print(OUT_PATH)


if __name__ == "__main__":
    main()

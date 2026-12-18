#!/usr/bin/env python3
"""把每日报告归档到 Cloudflare R2，并生成 Cloudflare Pages 静态归档站。

流程：
1. 把当前生成的根目录 index.html 上传到 R2：archive/{YYYY-MM-DD}.html
2. 列出 R2 中的 archive/*.html 与 news/*.db（新闻数据库记录）
3. 下载所有已有网页快照到 cloudflare_dist/archive/{date}.html
4. 对于只有数据库、没有网页快照的历史日期，直接读取 R2 上的 SQLite
   数据库生成简版历史记录页
5. 读取各日数据库统计（入库条数、平台数、Top 标题），生成归档首页
   cloudflare_dist/index.html

依赖环境变量（与 trendradar 远程存储一致）：
    S3_BUCKET_NAME / S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY
    S3_ENDPOINT_URL / S3_REGION（可选）

若未配置远程存储，则退化为旧行为：仅复制 index.html 单页。
"""

from __future__ import annotations

import html
import os
import re
import shutil
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BJ_TZ = timezone(timedelta(hours=8))
ROOT_INDEX = Path(os.environ.get("ARCHIVE_SOURCE_INDEX", "index.html"))
OUTPUT_DIR = Path(os.environ.get("ARCHIVE_OUTPUT_DIR", "cloudflare_dist"))
ARCHIVE_PREFIX = "archive/"
NEWS_PREFIX = "news/"
MAX_ARCHIVE_DAYS = int(os.environ.get("ARCHIVE_MAX_DAYS", "400"))
MAX_ITEMS_PER_PLATFORM = 30
WEEKDAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
MODE_LABEL = {"current": "当前榜单", "daily": "全天汇总", "incremental": "增量分析"}


def log(message: str) -> None:
    print(f"[archive] {message}", flush=True)


# ---------------------------------------------------------------------------
# 远程存储（Cloudflare R2 / S3 兼容）
# ---------------------------------------------------------------------------

def create_s3_client():
    """按 trendradar.RemoteStorageBackend 相同方式创建 S3 客户端。"""
    bucket = (os.environ.get("S3_BUCKET_NAME") or "").strip()
    access_key = (os.environ.get("S3_ACCESS_KEY_ID") or "").strip()
    secret_key = (os.environ.get("S3_SECRET_ACCESS_KEY") or "").strip()
    endpoint = (os.environ.get("S3_ENDPOINT_URL") or "").strip()
    region = (os.environ.get("S3_REGION") or "").strip()

    if not (bucket and access_key and secret_key and endpoint):
        return None, ""

    import boto3
    from botocore.config import Config

    use_sigv2 = "myqcloud.com" in endpoint.lower() or "aliyuncs.com" in endpoint.lower()
    config = Config(
        s3={"addressing_style": "virtual"},
        signature_version="s3" if use_sigv2 else "s3v4",
        connect_timeout=15,
        read_timeout=60,
        retries={"max_attempts": 3, "mode": "standard"},
    )
    kwargs = dict(
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=config,
    )
    if region:
        kwargs["region_name"] = region
    return boto3.client("s3", **kwargs), bucket


def list_keys(client, bucket: str, prefix: str) -> List[Dict[str, Any]]:
    keys: List[Dict[str, Any]] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(page.get("Contents", []))
    return keys


def object_exists(client, bucket: str, key: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in ("404", "NoSuchKey", "Not Found", "NotFound") or status == 404:
            return False
        raise


def download_to_file(client, bucket: str, key: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = client.get_object(Bucket=bucket, Key=key)
    try:
        with open(dest, "wb") as handle:
            for chunk in response["Body"].iter_chunks(chunk_size=1024 * 256):
                handle.write(chunk)
    finally:
        response["Body"].close()


def detect_report_mode(html_text: str) -> str:
    match = re.search(r"报告类型.{0,800}?(当前榜单|全天汇总|增量分析)", html_text, re.S)
    if not match:
        return "unknown"
    return {"当前榜单": "current", "全天汇总": "daily", "增量分析": "incremental"}[match.group(1)]


# ---------------------------------------------------------------------------
# SQLite 数据库读取（来自 R2 的 news/{date}.db）
# ---------------------------------------------------------------------------

def _safe_fetchall(cursor: sqlite3.Cursor, sql: str, params: Tuple[Any, ...] = ()) -> List[Tuple[Any, ...]]:
    try:
        return cursor.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []


def _valid_url(url: Any) -> str:
    if not isinstance(url, str):
        return ""
    url = url.strip()
    if url.startswith("http://") or url.startswith("https://"):
        return url
    return ""


def read_news_db(db_path: Path, include_items: bool = False) -> Optional[Dict[str, Any]]:
    """读取单日新闻数据库，返回统计信息；失败则返回 None。"""
    try:
        if not db_path.exists() or db_path.stat().st_size == 0:
            return None
        conn = sqlite3.connect(str(db_path))
    except sqlite3.Error as exc:
        log(f"打开数据库失败 {db_path.name}: {exc}")
        return None

    try:
        cur = conn.cursor()
        names = {}
        for row in _safe_fetchall(cur, "SELECT id, name FROM platforms"):
            if len(row) >= 2:
                names[row[0]] = row[1]

        count_rows = _safe_fetchall(cur, "SELECT COUNT(*) FROM news_items")
        item_count = int(count_rows[0][0]) if count_rows else 0
        if item_count == 0:
            return None

        platform_rows = _safe_fetchall(
            cur,
            "SELECT platform_id, COUNT(*) AS cnt FROM news_items "
            "GROUP BY platform_id ORDER BY cnt DESC",
        )
        platforms = [
            {"id": pid, "name": names.get(pid, str(pid)), "count": int(cnt)}
            for pid, cnt in platform_rows
        ]

        top_rows = _safe_fetchall(
            cur,
            "SELECT title, platform_id, rank, url FROM news_items "
            "ORDER BY CASE WHEN rank IS NULL THEN 1 ELSE 0 END, rank ASC, id ASC LIMIT 4",
        )
        if not top_rows:
            rows3 = _safe_fetchall(
                cur,
                "SELECT title, platform_id, rank FROM news_items "
                "ORDER BY CASE WHEN rank IS NULL THEN 1 ELSE 0 END, rank ASC, id ASC LIMIT 4",
            )
            top_rows = [(r[0], r[1], r[2], "") for r in rows3]
        top_titles = [
            {
                "title": str(title),
                "platform": names.get(pid, str(pid)),
                "rank": rank,
            }
            for title, pid, rank, _url in top_rows
        ]

        crawl_rows = _safe_fetchall(cur, "SELECT MAX(crawl_time) FROM crawl_records")
        latest_crawl = crawl_rows[0][0] if crawl_rows and crawl_rows[0] else None

        result: Dict[str, Any] = {
            "item_count": item_count,
            "platforms": platforms,
            "platform_count": len([p for p in platforms if p["id"]]),
            "top_titles": top_titles,
            "latest_crawl": latest_crawl,
            "platform_items": [],
        }

        if include_items:
            platform_items = []
            for platform in platforms:
                pid = platform["id"]
                rows = _safe_fetchall(
                    cur,
                    "SELECT title, rank, url FROM news_items WHERE platform_id = ? "
                    "ORDER BY CASE WHEN rank IS NULL THEN 1 ELSE 0 END, rank ASC, id ASC LIMIT ?",
                    (pid, MAX_ITEMS_PER_PLATFORM),
                )
                if not rows:
                    rows3 = _safe_fetchall(
                        cur,
                        "SELECT title, rank FROM news_items WHERE platform_id = ? "
                        "ORDER BY CASE WHEN rank IS NULL THEN 1 ELSE 0 END, rank ASC, id ASC LIMIT ?",
                        (pid, MAX_ITEMS_PER_PLATFORM),
                    )
                    rows = [(r[0], r[1], "") for r in rows3]
                platform_items.append(
                    {
                        "name": platform["name"],
                        "total": platform["count"],
                        "items": [
                            {"title": str(title), "rank": rank, "url": _valid_url(url)}
                            for title, rank, url in rows
                        ],
                    }
                )
            result["platform_items"] = platform_items
        return result
    except sqlite3.Error as exc:
        log(f"读取数据库失败 {db_path.name}: {exc}")
        return None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# HTML 渲染
# ---------------------------------------------------------------------------

BASE_STYLE = """
:root {
  --bg: #f4f2ed;
  --panel: #fffdf9;
  --panel-2: #f8f5ef;
  --ink: #1a1b1e;
  --ink-2: #3f434a;
  --muted: #777b84;
  --line: #e4dfd5;
  --accent: #c2410c;
  --accent-2: #9a3412;
  --accent-soft: #fdece1;
  --shadow: 0 1px 2px rgba(24, 20, 12, .04), 0 10px 30px -18px rgba(24, 20, 12, .22);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f1114;
    --panel: #171a1f;
    --panel-2: #1d2127;
    --ink: #f0f1f3;
    --ink-2: #c8ccd2;
    --muted: #8d949e;
    --line: #2a2f37;
    --accent: #fb923c;
    --accent-2: #fdba74;
    --accent-soft: #2c1c10;
    --shadow: 0 1px 2px rgba(0, 0, 0, .3), 0 16px 40px -24px rgba(0, 0, 0, .8);
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
    "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans SC", sans-serif;
  line-height: 1.6;
  font-size: 15px;
}
a { color: inherit; text-decoration: none; }
.wrap { max-width: 920px; margin: 0 auto; padding: 0 20px; }
.serif { font-family: "Songti SC", "Noto Serif SC", "Source Han Serif SC", Georgia, "Times New Roman", serif; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace; }
"""


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def weekday_label(date_str: str) -> str:
    try:
        return WEEKDAYS[datetime.strptime(date_str, "%Y-%m-%d").weekday()]
    except ValueError:
        return ""


def month_label(month_str: str) -> str:
    try:
        dt = datetime.strptime(month_str, "%Y-%m")
        return f"{dt.year} 年 {dt.month} 月"
    except ValueError:
        return month_str


def format_crawl_time(value: Any) -> str:
    if not value:
        return ""
    text = str(value).strip()
    match = re.search(r"(\d{2}:\d{2})", text)
    return match.group(1) if match else text[:16]


def render_index_page(entries: List[Dict[str, Any]], generated_at: str) -> str:
    total_days = len(entries)
    total_items = sum(int(e.get("item_count") or 0) for e in entries)
    date_range = "—"
    if entries:
        newest = entries[0]["date"]
        oldest = entries[-1]["date"]
        date_range = newest if newest == oldest else f"{oldest} → {newest}"
    latest_href = f"archive/{entries[0]['date']}.html" if entries else "#"

    # 按月份分组（entries 已按日期倒序）
    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    for entry in entries:
        month = entry["date"][:7]
        if not groups or groups[-1][0] != month:
            groups.append((month, []))
        groups[-1][1].append(entry)

    sections_html: List[str] = []
    for month, month_entries in groups:
        cards = []
        for entry in month_entries:
            date_str = entry["date"]
            day_num = date_str[8:10]
            wk = weekday_label(date_str)
            snapshot = bool(entry.get("has_snapshot"))
            item_count = entry.get("item_count")
            platform_count = entry.get("platform_count") or 0
            tags = [
                f'<span class="tag {"tag-snap" if snapshot else "tag-db"}">'
                f'{"网页快照" if snapshot else "数据库记录"}</span>'
            ]
            if item_count is not None:
                tags.append(f'<span class="tag">{int(item_count)} 条记录</span>')
            if platform_count:
                tags.append(f'<span class="tag">{platform_count} 个平台</span>')

            titles = [t.get("title", "") for t in (entry.get("top_titles") or [])][:2]
            titles_html = ""
            if titles:
                titles_html = (
                    '<div class="titles">'
                    + '<span class="dot">·</span>'.join(f"<span>{esc(t)}</span>" for t in titles)
                    + "</div>"
                )
            else:
                titles_html = '<div class="titles titles-empty">当日记录已归档，点击查看</div>'

            search_parts = [date_str, wk, " ".join(titles)]
            search_parts.extend(p.get("name", "") for p in entry.get("platforms", []))
            if not snapshot:
                search_parts.append("数据库记录")
            search_attr = esc(" ".join(search_parts).lower())

            cards.append(
                f'<a class="entry" href="archive/{date_str}.html" data-search="{search_attr}">'
                f'  <div class="datebox"><span class="day mono">{esc(day_num)}</span><span class="wk">{esc(wk)}</span></div>'
                f'  <div class="entry-body">'
                f'    <div class="meta">{"".join(tags)}</div>'
                f'    {titles_html}'
                f'  </div>'
                f'  <div class="arrow" aria-hidden="true">→</div>'
                f'</a>'
            )
        sections_html.append(
            f'<section class="month" data-month="{esc(month)}">'
            f'<h2 class="month-title"><span>{esc(month_label(month))}</span>'
            f'<span class="month-count">{len(month_entries)} 天</span></h2>'
            f'<div class="entries">{"".join(cards)}</div>'
            f'</section>'
        )

    body_sections = "".join(sections_html) if sections_html else (
        '<div class="empty">还没有归档记录，等待今晚 20:00 的第一次归档。</div>'
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>热榜雷达 · 归档</title>
<style>
{BASE_STYLE}
.hero {{
  padding: 44px 0 26px;
  border-bottom: 1px solid var(--line);
  position: relative;
}}
.hero::before {{
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--accent), transparent 65%);
}}
.brandline {{
  display: flex; align-items: center; gap: 10px;
  font-size: 12px; letter-spacing: .18em; text-transform: uppercase;
  color: var(--accent); font-weight: 600;
}}
.brandline .pulse {{
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 0 4px var(--accent-soft);
}}
h1 {{
  margin: 12px 0 8px;
  font-size: clamp(30px, 5vw, 42px);
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
}}
.sub {{
  margin: 0;
  color: var(--muted);
  font-size: 14px;
  max-width: 560px;
}}
.hero-actions {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
  margin-top: 22px;
}}
.btn {{
  display: inline-flex; align-items: center; gap: 8px;
  background: var(--accent); color: #fff8f3;
  padding: 9px 16px; border-radius: 999px;
  font-size: 13px; font-weight: 600;
  transition: transform .15s ease, background .15s ease;
}}
.btn:hover {{ background: var(--accent-2); transform: translateY(-1px); }}
.generated {{ color: var(--muted); font-size: 12px; }}

.stats {{
  display: grid; grid-template-columns: repeat(3, 1fr);
  margin: 26px 0 8px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 14px;
  box-shadow: var(--shadow);
  overflow: hidden;
}}
.stat {{ padding: 16px 20px; }}
.stat + .stat {{ border-left: 1px solid var(--line); }}
.stat .num {{ font-size: 24px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; }}
.stat .lbl {{ margin-top: 4px; color: var(--muted); font-size: 12px; }}

.searchbar {{
  position: sticky; top: 0; z-index: 5;
  padding: 14px 0 12px;
  background: color-mix(in srgb, var(--bg) 88%, transparent);
  backdrop-filter: blur(10px);
}}
.searchbox {{
  display: flex; align-items: center; gap: 10px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0 14px;
  box-shadow: var(--shadow);
}}
.searchbox svg {{ flex: none; color: var(--muted); }}
.searchbox input {{
  flex: 1; min-width: 0;
  border: 0; outline: 0; background: transparent;
  color: var(--ink);
  font: inherit;
  padding: 12px 0;
}}
.searchbox input::placeholder {{ color: var(--muted); }}
.search-result {{ color: var(--muted); font-size: 12px; white-space: nowrap; }}

main {{ padding-bottom: 40px; }}
.month {{ margin-top: 22px; }}
.month-title {{
  display: flex; align-items: baseline; justify-content: space-between;
  margin: 0 0 10px;
  font-size: 14px; font-weight: 700; color: var(--ink-2);
}}
.month-count {{ color: var(--muted); font-weight: 400; font-size: 12px; }}
.entries {{ display: flex; flex-direction: column; gap: 8px; }}
.entry {{
  display: grid;
  grid-template-columns: 62px 1fr 24px;
  align-items: center;
  gap: 14px;
  padding: 14px 16px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 13px;
  box-shadow: var(--shadow);
  transition: border-color .15s ease, transform .15s ease, background .15s ease;
}}
.entry:hover {{
  border-color: var(--accent);
  transform: translateY(-1px);
}}
.entry[hidden] {{ display: none; }}
.datebox {{
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  border-right: 1px solid var(--line);
  padding-right: 12px;
}}
.datebox .day {{ font-size: 24px; font-weight: 700; line-height: 1.1; letter-spacing: -0.03em; }}
.datebox .wk {{ color: var(--muted); font-size: 11px; margin-top: 2px; }}
.entry-body {{ min-width: 0; }}
.meta {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.tag {{
  display: inline-flex; align-items: center;
  padding: 1px 8px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--panel-2);
  color: var(--ink-2);
  font-size: 11px; line-height: 1.7;
  white-space: nowrap;
}}
.tag-snap {{ background: var(--accent-soft); border-color: transparent; color: var(--accent-2); }}
.tag-db {{ background: transparent; border-style: dashed; color: var(--muted); }}
.titles {{
  margin-top: 7px;
  color: var(--ink-2);
  font-size: 13px;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}}
.titles .dot {{ color: var(--muted); margin: 0 6px; }}
.titles-empty {{ color: var(--muted); }}
.arrow {{ color: var(--muted); font-size: 18px; transition: transform .15s ease, color .15s ease; text-align: right; }}
.entry:hover .arrow {{ color: var(--accent); transform: translateX(2px); }}
.month[hidden] {{ display: none; }}
.empty {{
  margin: 30px 0; padding: 30px 20px;
  border: 1px dashed var(--line); border-radius: 14px;
  text-align: center; color: var(--muted);
}}
footer {{
  border-top: 1px solid var(--line);
  padding: 20px 0 36px;
  color: var(--muted);
  font-size: 12px;
}}
footer strong {{ color: var(--ink-2); font-weight: 600; }}
@media (max-width: 640px) {{
  .hero {{ padding-top: 32px; }}
  .stats {{ grid-template-columns: 1fr; }}
  .stat + .stat {{ border-left: 0; border-top: 1px solid var(--line); }}
  .entry {{ grid-template-columns: 48px 1fr 16px; gap: 10px; padding: 12px; }}
  .datebox .day {{ font-size: 20px; }}
  .datebox {{ padding-right: 8px; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="brandline"><span class="pulse"></span>Daily News Radar · Archive</div>
    <h1 class="serif">热榜雷达 · 归档</h1>
    <p class="sub">全网热点榜单聚合，每天北京时间 20:00 自动生成当日汇总并归档。点击任意一天查看完整报告。</p>
    <div class="hero-actions">
      <a class="btn" href="{esc(latest_href)}">查看最新一期 <span aria-hidden="true">→</span></a>
      <span class="generated">归档生成于 {esc(generated_at)}</span>
    </div>
    <div class="stats">
      <div class="stat"><div class="num mono">{total_days}</div><div class="lbl">已归档天数</div></div>
      <div class="stat"><div class="num mono">{total_items}</div><div class="lbl">数据库累计记录</div></div>
      <div class="stat"><div class="num mono" style="font-size:15px;line-height:1.5">{esc(date_range)}</div><div class="lbl">覆盖日期范围</div></div>
    </div>
  </header>

  <div class="searchbar">
    <label class="searchbox">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
        <circle cx="11" cy="11" r="7"></circle><path d="m20 20-3.2-3.2"></path>
      </svg>
      <input id="q" type="search" placeholder="搜索日期、星期或标题关键词…" autocomplete="off" aria-label="搜索归档">
      <span class="search-result" id="result-count"></span>
    </label>
  </div>

  <main id="archive-list">
    {body_sections}
    <div class="empty" id="no-result" hidden>没有匹配的归档日期，换个关键词试试。</div>
  </main>
</div>
<footer>
  <div class="wrap">
    <strong>数据来源：</strong>Cloudflare R2 远程存储 · 归档页每次运行时从 R2 读取 news/*.db 数据库记录与 archive/*.html 网页快照生成 ·
    每天北京时间 20:00 自动更新
  </div>
</footer>
<script>
(function () {{
  var input = document.getElementById('q');
  if (!input) return;
  var sections = Array.prototype.slice.call(document.querySelectorAll('.month'));
  var entries = Array.prototype.slice.call(document.querySelectorAll('.entry'));
  var counter = document.getElementById('result-count');
  var noResult = document.getElementById('no-result');
  function apply() {{
    var q = input.value.trim().toLowerCase();
    var visible = 0;
    entries.forEach(function (el) {{
      var hay = el.getAttribute('data-search') || '';
      var show = !q || hay.indexOf(q) !== -1;
      el.hidden = !show;
      if (show) visible++;
    }});
    sections.forEach(function (sec) {{
      var any = sec.querySelector('.entry:not([hidden])');
      sec.hidden = !any;
    }});
    if (counter) counter.textContent = q ? ('匹配 ' + visible + ' 天') : '';
    if (noResult) noResult.hidden = !(q && visible === 0);
  }}
  input.addEventListener('input', apply);
  apply();
}})();
</script>
</body>
</html>
"""


def render_db_fallback_page(date_str: str, stats: Optional[Dict[str, Any]]) -> str:
    """为只有数据库记录、没有 HTML 快照的历史日期生成简版归档页。"""
    title = f"热榜雷达 · {date_str} 数据库记录"
    if not stats or not stats.get("platform_items"):
        content = '<div class="empty">这一天的数据库记录为空或暂时无法读取。</div>'
        meta_html = ""
    else:
        meta_html = (
            f'<span class="chip">{esc(stats["item_count"])} 条记录</span>'
            f'<span class="chip">{esc(stats["platform_count"])} 个平台</span>'
        )
        latest = format_crawl_time(stats.get("latest_crawl"))
        if latest:
            meta_html += f'<span class="chip">最近抓取 {esc(latest)}</span>'
        sections = []
        for platform in stats["platform_items"]:
            lis = []
            for idx, item in enumerate(platform["items"], start=1):
                rank = item.get("rank")
                rank_text = f"#{rank}" if rank not in (None, "") else f"{idx}."
                title_text = esc(item.get("title", ""))
                url = item.get("url", "")
                if url:
                    link = f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{title_text}</a>'
                else:
                    link = f"<span>{title_text}</span>"
                lis.append(f'<li><span class="rk mono">{esc(rank_text)}</span>{link}</li>')
            sections.append(
                f'<section class="platform">'
                f'<h2><span>{esc(platform["name"])}</span>'
                f'<span class="cnt">{esc(platform["total"])} 条</span></h2>'
                f'<ol>{"".join(lis)}</ol>'
                f'</section>'
            )
        content = "".join(sections)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>
{BASE_STYLE}
.topbar {{
  border-bottom: 1px solid var(--line);
  padding: 18px 0;
}}
.topbar .wrap {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
.back {{ color: var(--accent); font-size: 13px; font-weight: 600; }}
.back:hover {{ text-decoration: underline; }}
.stamp {{ color: var(--muted); font-size: 12px; }}
.page-head {{ padding: 30px 0 8px; }}
.kicker {{ color: var(--accent); letter-spacing: .16em; text-transform: uppercase; font-size: 11px; font-weight: 700; }}
h1 {{ margin: 8px 0 10px; font-size: clamp(26px, 4vw, 34px); line-height: 1.2; letter-spacing: -0.02em; }}
.notice {{
  margin: 12px 0 0;
  padding: 12px 14px;
  background: var(--accent-soft);
  border: 1px solid color-mix(in srgb, var(--accent) 25%, transparent);
  border-radius: 10px;
  color: var(--accent-2);
  font-size: 13px;
}}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
.chip {{
  padding: 3px 10px; border-radius: 999px;
  background: var(--panel); border: 1px solid var(--line);
  color: var(--ink-2); font-size: 12px;
}}
.platform {{
  margin-top: 18px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 14px;
  box-shadow: var(--shadow);
  overflow: hidden;
}}
.platform h2 {{
  display: flex; justify-content: space-between; align-items: baseline;
  margin: 0; padding: 13px 18px;
  font-size: 15px;
  border-bottom: 1px solid var(--line);
  background: var(--panel-2);
}}
.platform .cnt {{ color: var(--muted); font-size: 12px; font-weight: 400; }}
.platform ol {{ list-style: none; margin: 0; padding: 6px 0; }}
.platform li {{
  display: flex; gap: 10px; align-items: baseline;
  padding: 8px 18px;
  font-size: 14px;
}}
.platform li + li {{ border-top: 1px dashed var(--line); }}
.platform li a {{ color: var(--ink); }}
.platform li a:hover {{ color: var(--accent); text-decoration: underline; }}
.rk {{ flex: none; width: 34px; color: var(--muted); font-size: 12px; }}
.empty {{ margin: 30px 0; padding: 30px 20px; border: 1px dashed var(--line); border-radius: 14px; text-align: center; color: var(--muted); }}
footer {{ border-top: 1px solid var(--line); margin-top: 34px; padding: 18px 0 34px; color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<div class="topbar">
  <div class="wrap">
    <a class="back" href="../index.html">← 返回归档</a>
    <span class="stamp">热榜雷达 · 历史记录</span>
  </div>
</div>
<div class="wrap">
  <header class="page-head">
    <div class="kicker">Archive · Database Record</div>
    <h1 class="serif">{esc(date_str)} <span style="color:var(--muted);font-weight:400;font-size:.6em">{esc(weekday_label(date_str))}</span></h1>
    <div class="notice">这一天没有保存网页快照，以下内容直接读取自 Cloudflare R2 中的 <span class="mono">news/{esc(date_str)}.db</span> 数据库记录。</div>
    <div class="chips">{meta_html}</div>
  </header>
  <main>{content}</main>
</div>
<footer>
  <div class="wrap">数据来源：Cloudflare R2 远程存储 · 归档页每天北京时间 20:00 自动更新</div>
</footer>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 构建流程
# ---------------------------------------------------------------------------

def fallback_single_page(reason: str) -> None:
    log(f"{reason}，回退为单页部署（仅 index.html）")
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT_INDEX, OUTPUT_DIR / "index.html")


def build_archive_site() -> None:
    now = datetime.now(BJ_TZ)
    today = now.strftime("%Y-%m-%d")
    generated_at = now.strftime("%Y-%m-%d %H:%M")

    if not ROOT_INDEX.exists():
        raise SystemExit("❌ 未找到根目录 index.html，无法归档")

    report_html = ROOT_INDEX.read_text(encoding="utf-8", errors="ignore")
    mode = detect_report_mode(report_html)
    log(f"当前报告模式: {mode}（{MODE_LABEL.get(mode, '未知')}），归档日期: {today}")

    try:
        client, bucket = create_s3_client()
    except Exception as exc:  # boto3 未安装等
        fallback_single_page(f"初始化远程存储客户端失败: {exc}")
        return
    if client is None:
        fallback_single_page("未配置 S3/R2 远程存储环境变量")
        return

    temp_dir = Path(tempfile.mkdtemp(prefix="nr_archive_"))
    try:
        # 1. 上传当天的报告快照到 R2
        today_key = f"{ARCHIVE_PREFIX}{today}.html"
        try:
            exists = object_exists(client, bucket, today_key)
            if exists and mode != "daily":
                log(f"R2 已存在 {today_key}（日报快照），当前非日报模式，不覆盖")
            else:
                client.put_object(
                    Bucket=bucket,
                    Key=today_key,
                    Body=report_html.encode("utf-8"),
                    ContentType="text/html; charset=utf-8",
                )
                log(f"已上传今日报告快照 -> {today_key}")
        except Exception as exc:
            log(f"上传今日报告快照失败: {exc}")

        # 2. 列出归档快照与数据库记录
        try:
            archive_objs = list_keys(client, bucket, ARCHIVE_PREFIX)
            news_objs = list_keys(client, bucket, NEWS_PREFIX)
        except Exception as exc:
            fallback_single_page(f"读取 R2 对象列表失败: {exc}")
            return

        date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        archive_dates = set()
        for obj in archive_objs:
            key = obj.get("Key", "")
            if key.startswith(ARCHIVE_PREFIX) and key.endswith(".html"):
                date_part = key[len(ARCHIVE_PREFIX):-5]
                if date_re.match(date_part):
                    archive_dates.add(date_part)

        db_dates = set()
        for obj in news_objs:
            key = obj.get("Key", "")
            if key.startswith(NEWS_PREFIX) and key.endswith(".db"):
                date_part = key[len(NEWS_PREFIX):-3]
                if date_re.match(date_part):
                    db_dates.add(date_part)

        all_dates = sorted(archive_dates | db_dates, reverse=True)
        if len(all_dates) > MAX_ARCHIVE_DAYS:
            log(f"日期数量 {len(all_dates)} 超过上限 {MAX_ARCHIVE_DAYS}，仅保留最近的日期")
            all_dates = all_dates[:MAX_ARCHIVE_DAYS]

        log(
            f"R2 对象统计: archive 快照 {len(archive_dates)} 天, "
            f"news 数据库 {len(db_dates)} 天, 本次归档 {len(all_dates)} 天"
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        archive_out = OUTPUT_DIR / "archive"
        archive_out.mkdir(parents=True, exist_ok=True)

        def process_date(date_str: str) -> Dict[str, Any]:
            has_snapshot = date_str in archive_dates
            stats: Optional[Dict[str, Any]] = None
            need_db = (date_str in db_dates) or not has_snapshot

            if need_db and date_str in db_dates:
                db_file = temp_dir / f"news_{date_str}.db"
                try:
                    download_to_file(client, bucket, f"{NEWS_PREFIX}{date_str}.db", db_file)
                    stats = read_news_db(db_file, include_items=not has_snapshot)
                except Exception as exc:
                    log(f"读取 {date_str} 数据库失败: {exc}")
                finally:
                    try:
                        db_file.unlink(missing_ok=True)
                    except OSError:
                        pass

            page_path = archive_out / f"{date_str}.html"
            if has_snapshot:
                try:
                    download_to_file(client, bucket, f"{ARCHIVE_PREFIX}{date_str}.html", page_path)
                except Exception as exc:
                    log(f"下载 {date_str} 网页快照失败，改用数据库记录页: {exc}")
                    has_snapshot = False
                    try:
                        page_path.write_text(
                            render_db_fallback_page(date_str, stats), encoding="utf-8"
                        )
                    except OSError:
                        pass
            else:
                page_path.write_text(render_db_fallback_page(date_str, stats), encoding="utf-8")

            return {
                "date": date_str,
                "has_snapshot": has_snapshot,
                "item_count": (stats or {}).get("item_count"),
                "platform_count": (stats or {}).get("platform_count", 0),
                "platforms": (stats or {}).get("platforms", []),
                "top_titles": (stats or {}).get("top_titles", []),
            }

        entries: List[Dict[str, Any]] = []
        if all_dates:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for entry in pool.map(process_date, all_dates):
                    entries.append(entry)
            entries.sort(key=lambda e: e["date"], reverse=True)

        snapshot_days = sum(1 for e in entries if e["has_snapshot"])
        db_only_days = len(entries) - snapshot_days
        log(f"归档页生成完成: 网页快照 {snapshot_days} 天, 数据库记录页 {db_only_days} 天")

        index_html = render_index_page(entries, generated_at)
        (OUTPUT_DIR / "index.html").write_text(index_html, encoding="utf-8")
        log(f"归档首页已生成: {OUTPUT_DIR / 'index.html'}（{len(index_html)} 字符）")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    started = time.time()
    build_archive_site()
    log(f"完成，耗时 {time.time() - started:.1f}s")

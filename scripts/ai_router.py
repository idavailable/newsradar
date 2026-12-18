#!/usr/bin/env python3
# coding=utf-8
"""按「过期时间最早优先」在百炼免费额度模型间轮换，全部不可用时回退 DeepSeek 官方。

流程:
1. 读取 config/ai_models.json 的模型清单；
2. 剔除已过期模型（北京时间），其余按 expiry 升序排序 —— 先到期先用，避免额度过期作废；
3. 逐个发最小探测请求（max_tokens=1）：HTTP 200 视为可用；额度用尽 / 已过期 / 已下线 / 其他异常均跳过；
4. 将「可用百炼模型（按顺序）+ DeepSeek 兜底」组成候选链，写入 $GITHUB_ENV：
     AI_MODEL / AI_API_BASE / AI_API_KEY  —— 当前选中（链首）模型
     AI_ROUTER_CHAIN                      —— JSON 候选链，供 trendradar/ai/client.py 运行时失败自动顺延
5. 若模型清单全部不可用（或未配置 BAILIAN_API_KEY），直接回退 config 里的 DeepSeek 官方配置。

本地调试:
    python scripts/ai_router.py --dry-run
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "config" / "ai_models.json"
PROBE_TIMEOUT = 25


def beijing_today() -> date:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Shanghai")).date()
    except Exception:
        return datetime.now(timezone(timedelta(hours=8))).date()


def mask(key: str) -> str:
    return f"{key[:6]}******" if len(key) >= 6 else "******"


def extract_error(body: str) -> str:
    """尽量从错误响应里抽出可读信息。"""
    try:
        data = json.loads(body)
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            code = err.get("code") or err.get("type") or ""
            msg = err.get("message") or ""
            return f"{code}: {msg}"[:240] if code or msg else str(err)[:240]
        if isinstance(err, str):
            return err[:240]
        if isinstance(data, dict) and (data.get("code") or data.get("message")):
            return f"{data.get('code', '')}: {data.get('message', '')}"[:240]
    except Exception:
        pass
    return " ".join(body.split())[:240]


def probe_model(base_url: str, api_key: str, model: str) -> tuple[bool, str, float]:
    """发一个最大 1 token 的最小请求，验证模型当前是否仍可调用。"""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT) as resp:
            resp.read()
            elapsed = time.time() - start
            if resp.status == 200:
                return True, "HTTP 200", elapsed
            return False, f"HTTP {resp.status}", elapsed
    except urllib.error.HTTPError as e:
        elapsed = time.time() - start
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        detail = extract_error(body)
        return False, f"HTTP {e.code}" + (f" ({detail})" if detail else ""), elapsed
    except Exception as e:  # 超时 / 连接失败等
        elapsed = time.time() - start
        return False, f"{type(e).__name__}: {str(e)[:200]}", elapsed


def write_github_env(values: dict, enabled: bool) -> None:
    env_file = os.environ.get("GITHUB_ENV", "")
    if not enabled or not env_file:
        return
    with open(env_file, "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="只打印选择结果，不写入 $GITHUB_ENV")
    args = parser.parse_args()

    if not CATALOG_PATH.exists():
        print(f"[AI路由] 模型清单不存在: {CATALOG_PATH}")
        return 1

    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    base_url = (catalog.get("base_url") or "").strip()
    bailian_key = (os.environ.get(catalog.get("api_key_env", "BAILIAN_API_KEY")) or "").strip()
    fallback_cfg = catalog.get("fallback") or {}
    fallback_model = (fallback_cfg.get("model") or "deepseek/deepseek-v4-flash").strip()
    fallback_base = (fallback_cfg.get("api_base") or "").strip()
    fallback_key_env = fallback_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
    fallback_key = (
        os.environ.get(fallback_key_env)
        or os.environ.get("AI_API_KEY", "")
    ).strip()

    today = beijing_today()
    print(f"[AI路由] 今天是 {today.isoformat()}（北京时间）")

    # 1. 过滤已过期并按过期时间升序（先到期先用）
    models = catalog.get("models") or []
    expired, candidates = [], []
    for item in models:
        name = (item.get("name") or "").strip()
        expiry_s = (item.get("expiry") or "").strip()
        if not name or not expiry_s:
            continue
        try:
            expiry = date.fromisoformat(expiry_s)
        except ValueError:
            print(f"[AI路由] 忽略格式错误的过期日期: {name} -> {expiry_s}")
            continue
        if expiry < today:
            expired.append((name, expiry))
        else:
            candidates.append((expiry, name, (expiry - today).days))

    candidates.sort(key=lambda x: (x[0], x[1]))
    if expired:
        print("[AI路由] 已过期模型（跳过）: " + ", ".join(f"{n}（{e} 到期）" for n, e in expired))

    chain = []  # 运行时候选链（放进 AI_ROUTER_CHAIN）

    # 2. 依次探测未过期模型，可用的进入候选链
    if not bailian_key:
        print(f"[AI路由] 未配置 {catalog.get('api_key_env', 'BAILIAN_API_KEY')}，跳过全部百炼模型")
    elif not base_url:
        print("[AI路由] 模型清单缺少 base_url，跳过全部百炼模型")
    elif not candidates:
        print("[AI路由] 没有未过期的百炼模型")
    else:
        print(f"[AI路由] 未过期模型 {len(candidates)} 个（按过期时间升序，先到期先用）:")
        for idx, (expiry, name, days) in enumerate(candidates, 1):
            print(f"   {idx}. {name:<28} 到期 {expiry}（剩 {days} 天）")
        print(f"[AI路由] 开始逐个探测（Key {mask(bailian_key)}）...")
        for expiry, name, days in candidates:
            ok, detail, elapsed = probe_model(base_url, bailian_key, name)
            if ok:
                print(f"[AI路由] ✅ {name} 可用 ({detail}, {elapsed:.1f}s)")
                chain.append(
                    {
                        "model": f"openai/{name}",
                        "api_base": base_url,
                        "api_key": bailian_key,
                        "label": f"{name}（百炼，{expiry} 到期）",
                    }
                )
            else:
                print(f"[AI路由] ❌ {name} 不可用，跳过 ({detail}, {elapsed:.1f}s)")

    # 3. DeepSeek 官方永远放在最后兜底
    if fallback_key:
        chain.append(
            {
                "model": fallback_model,
                "api_base": fallback_base,
                "api_key": fallback_key,
                "label": f"{fallback_model}（DeepSeek 官方兜底）",
            }
        )
    else:
        print(f"[AI路由] 未配置 {fallback_key_env}（DeepSeek 兜底 Key），无兜底可用")

    if not chain:
        print("[AI路由] ⚠️ 没有任何可用模型（百炼全部不可用且未配置 DeepSeek Key）")
        return 0

    first = chain[0]
    used_bailian = len(chain) > 0 and first["model"].startswith("openai/")
    if used_bailian:
        print(f"[AI路由] 本次使用百炼模型: {first['label']}")
    else:
        print(f"[AI路由] 无可用百炼模型，回退: {first['label']}")
    rest = chain[1:]
    if rest:
        print("[AI路由] 失败/额度用尽时的顺延顺序: " + " → ".join(c["label"] for c in rest))

    values = {
        "AI_MODEL": first["model"],
        "AI_API_BASE": first.get("api_base", "") or "",
        "AI_API_KEY": first["api_key"],
        "AI_ROUTER_CHAIN": json.dumps(chain, ensure_ascii=False, separators=(",", ":")),
    }
    write_github_env(values, enabled=not args.dry_run)
    if not args.dry_run and os.environ.get("GITHUB_ENV"):
        print("[AI路由] 已写入 $GITHUB_ENV: AI_MODEL / AI_API_BASE / AI_API_KEY / AI_ROUTER_CHAIN")
    return 0


if __name__ == "__main__":
    sys.exit(main())

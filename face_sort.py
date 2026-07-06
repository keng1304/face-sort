#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""face_sort.py — 本地人臉自動分群歸檔（活動紀錄 / 棚拍人物分類）

拍完一批照片 → 匯出到一個資料夾 → 跑這支 → 自動把「同一個人」的照片
分到各自的資料夾。全本地、免費、離線、免事先幫任何人建檔。

流程：偵測每張照片的人臉 → 取 512 維向量（InsightFace buffalo_l）
      → DBSCAN 分群（同一個人聚成一群）→ 複製照片到 person_XX/ 資料夾。

一張多人照 = 複製進每個出現的人的資料夾（活動紀錄場景）；
棚拍單人 = 只進一個資料夾。同一支腳本兩種場景通吃。

安全預設：
  - 只「複製」不移動，原始資料夾完全不動（可逆）
  - dry-run 預設，只印分群結果；要真的搬檔加 --apply
  - 認不出/太模糊的臉 → _unsorted/；沒偵測到臉 → _no_face/

用法：
  python3 face_sort.py /path/to/photos                    # dry-run，只印會怎麼分
  python3 face_sort.py /path/to/photos --apply            # 複製到 <photos>_sorted/
  python3 face_sort.py /path/to/photos --apply --eps 0.55 # 分太細/太粗時調這個
  python3 face_sort.py /path/to/photos --out ~/桌面/分類   # 自訂輸出位置

調參速記（分群結果不理想時）：
  --eps 越大 → 越容易把不同人歸成同一群（分得更粗）。預設 0.5。
              同一人被拆成兩群 → 調高到 0.55~0.6；不同人被混在一起 → 調低到 0.4~0.45。
  --min 一個人至少要有幾張才成群，預設 3。棚拍每人張數少 → 設 2。
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def load_bgr(path: Path):
    """讀圖回傳 BGR numpy（InsightFace 要 BGR）。用 PIL 讀以支援中文路徑 + 多格式。"""
    from PIL import Image
    try:
        import pillow_heif  # noqa: F401  HEIC 支援（可選）
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        print(f"  ⚠️  讀不了 {path.name}：{e}")
        return None
    rgb = np.asarray(img)
    return rgb[:, :, ::-1].copy()  # RGB → BGR


def get_embeddings(photos, args):
    """回傳 (X 向量陣列, face_photo_idx, no_face)。命中快取就跳過重掃。"""
    import hashlib

    # 快取鍵 = 檔案清單(路徑+大小+改檔時間)+偵測解析度；任一變動就失效重掃
    sig = "|".join(f"{p}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in photos)
    sig += f"|det{args.det_size}"
    key = hashlib.md5(sig.encode()).hexdigest()
    cache_dir = Path.home() / ".cache" / "facesort"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{key}.npz"

    if cache.exists() and not args.no_cache:
        d = np.load(cache, allow_pickle=True)
        print(f"⚡ 命中向量快取（{cache.name[:12]}…），跳過重掃 {len(photos)} 張")
        return d["X"], list(d["idx"]), list(d["no_face"])

    try:
        from insightface.app import FaceAnalysis
    except ImportError:
        sys.exit("❌ 缺 insightface。先裝：pip install insightface pillow pillow-heif")
    print("🧠 載入 InsightFace buffalo_l（第一次會下載模型，約 300MB）…")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(args.det_size, args.det_size))

    embeddings, face_photo_idx, no_face = [], [], []
    for i, p in enumerate(photos):
        img = load_bgr(p)
        if img is None:
            no_face.append(i)
            continue
        faces = app.get(img)
        if not faces:
            no_face.append(i)
        for f in faces:
            embeddings.append(f.normed_embedding)
            face_photo_idx.append(i)
        print(f"  [{i+1}/{len(photos)}] {p.name} → {len(faces)} 張臉")

    X = np.array(embeddings)
    np.savez(cache, X=X, idx=np.array(face_photo_idx),
             no_face=np.array(no_face))
    return X, face_photo_idx, no_face


def main():
    ap = argparse.ArgumentParser(description="本地人臉自動分群歸檔")
    ap.add_argument("src", help="照片資料夾")
    ap.add_argument("--out", help="輸出資料夾（預設 <src>_sorted）")
    ap.add_argument("--apply", action="store_true", help="真的複製檔案（不加=dry-run 只印）")
    ap.add_argument("--eps", type=float, default=0.5, help="DBSCAN 距離門檻，預設 0.5")
    ap.add_argument("--min", type=int, default=3, dest="min_samples",
                    help="一個人最少幾張才成群，預設 3（棚拍設 2）")
    ap.add_argument("--people", type=int,
                    help="已知人數就填這個 → 強制切成剛好 N 群（比調 eps 穩，"
                         "適合棚拍/形象照這種人數確定的場景）")
    ap.add_argument("--drop-tiny", type=int, default=3, dest="drop_tiny",
                    help="照片數少於這個的群 = 背景路人臉雜訊，自動丟進 _unsorted。"
                         "預設 3。搭配 --people 時建議人數填『真人數+1』再靠這個濾掉雜訊群")
    ap.add_argument("--recurse", action="store_true", help="含子資料夾")
    ap.add_argument("--det-size", type=int, default=640, help="偵測解析度，預設 640")
    ap.add_argument("--sweep", action="store_true",
                    help="只掃一遍臉，印出不同 eps 各分成幾群，幫你挑對的值（不搬檔）")
    ap.add_argument("--no-cache", action="store_true", help="不用向量快取，強制重掃")
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    if not src.is_dir():
        sys.exit(f"❌ 找不到資料夾：{src}")
    out = Path(args.out).expanduser() if args.out else src.parent / f"{src.name}_sorted"

    # 收集圖片
    globber = src.rglob("*") if args.recurse else src.glob("*")
    photos = sorted(p for p in globber if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not photos:
        sys.exit(f"❌ {src} 裡沒有圖片")
    print(f"📷 找到 {len(photos)} 張照片")

    # 取臉部向量（有快取就跳過重掃 — 調參時秒回）
    X, face_photo_idx, no_face = get_embeddings(photos, args)
    if len(X) == 0:
        sys.exit("❌ 所有照片都沒偵測到臉，無法分群")

    from sklearn.cluster import DBSCAN

    def count_persons(eps):
        lbls = DBSCAN(eps=eps, min_samples=args.min_samples,
                      metric="cosine").fit_predict(X)
        return len(set(lbls) - {-1})

    # ── sweep 模式：印各 eps 分幾群，幫 Keng 挑對的值 ──
    if args.sweep:
        print("\n" + "=" * 48)
        print(f"eps 掃描（min={args.min_samples}）— 挑「群數 = 實際人數」那行")
        print("=" * 48)
        for e in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            print(f"  --eps {e:.2f}  →  {count_persons(e)} 群")
        print("\n挑好後：python face_sort.py <資料夾> --eps <值> --apply")
        return

    # 分群：知道人數 → Agglomerative 強制切 N 群；不知道 → DBSCAN 自動找
    if args.people:
        from sklearn.cluster import AgglomerativeClustering
        try:
            labels = AgglomerativeClustering(
                n_clusters=args.people, metric="cosine",
                linkage="average").fit_predict(X)
        except TypeError:  # 舊版 sklearn 用 affinity=
            labels = AgglomerativeClustering(
                n_clusters=args.people, affinity="cosine",
                linkage="average").fit_predict(X)
        method = f"指定人數={args.people}（Agglomerative）"
    else:
        labels = DBSCAN(eps=args.eps, min_samples=args.min_samples,
                        metric="cosine").fit_predict(X)
        method = f"自動偵測（DBSCAN eps={args.eps} min={args.min_samples}）"

    # label → 該群包含哪些照片（去重）
    clusters = {}
    for lbl, pidx in zip(labels, face_photo_idx):
        clusters.setdefault(int(lbl), set()).add(pidx)

    # 太小的群 = 背景路人/反光雜訊 → 併進 _unsorted
    noise = clusters.pop(-1, set())
    dropped = 0
    for lbl in [l for l in clusters if len(clusters[l]) < args.drop_tiny]:
        noise |= clusters.pop(lbl)
        dropped += 1
    if noise:
        clusters[-1] = noise
    person_labels = sorted(l for l in clusters if l != -1)
    if dropped:
        method += f"，濾掉 {dropped} 個雜訊小群"

    # ── 報告 ──
    print("\n" + "=" * 48)
    print(f"分群結果：{len(person_labels)} 個人物  |  {method}")
    print("=" * 48)
    for n, lbl in enumerate(person_labels, 1):
        print(f"  person_{n:02d}  →  {len(clusters[lbl])} 張")
    if -1 in clusters:
        print(f"  _unsorted  →  {len(clusters[-1])} 張（認不出/太模糊的臉）")
    if no_face:
        print(f"  _no_face   →  {len(no_face)} 張（沒偵測到臉）")

    if not args.apply:
        print(f"\n🟡 這是 dry-run（沒動任何檔案）。滿意就加 --apply 複製到：\n   {out}")
        print("   分不好就調 --eps / --min（見檔頭「調參速記」）")
        return

    # ── 實際複製 ──
    def copy_into(folder_name, photo_indices):
        d = out / folder_name
        d.mkdir(parents=True, exist_ok=True)
        for pidx in sorted(photo_indices):
            shutil.copy2(photos[pidx], d / photos[pidx].name)

    out.mkdir(parents=True, exist_ok=True)
    for n, lbl in enumerate(person_labels, 1):
        copy_into(f"person_{n:02d}", clusters[lbl])
    if -1 in clusters:
        copy_into("_unsorted", clusters[-1])
    if no_face:
        copy_into("_no_face", no_face)
    print(f"\n✅ 完成，已複製到：{out}")
    print("   原始資料夾沒動。逐一開資料夾把 person_XX 改成真名即可。")


if __name__ == "__main__":
    main()

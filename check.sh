#!/bin/sh
# Regenerates every number quoted in README.md.
# Needs python3, numpy, scipy, and the capture files from the UCI Kitsune
# release (dataset 516) unpacked into $KIT_DIR as NAME_dataset.csv.gz and
# NAME_labels.csv.gz. active_wiretap is enough for the boundary measurement.
set -e
DIR=${KIT_DIR:-./kit}
mkdir -p results

echo "== 1. the training stop, from the upstream source, no data needed"
curl -sL https://raw.githubusercontent.com/ymirsky/Kitsune-py/master/KitNET/KitNET.py | grep -n "n_trained >"

echo "== 2. the two-row measurement, pinned"
python3 audit3.py --dir "$DIR" --only active_wiretap | tee results/active_wiretap_pinned.json

echo "== 3. the same measurement, unpinned: the two rows past the boundary come from the scored block"
sed 's/i>=train+WARM/i>=train-1/' audit3.py > audit3_unpinned.py
python3 audit3_unpinned.py --dir "$DIR" --only active_wiretap | tee results/active_wiretap_unpinned.json
echo "   compare train_rows in both files: that is the boundary, printed rather than assumed"

echo "== 4. fixed and rolling columns, all eight captures"
for c in active_wiretap arp_mitm fuzzing os_scan ssdp_flood ssl_renegotiation syn_dos video_injection; do
  python3 audit3.py --dir "$DIR" --only "$c" | tee "results/${c}.json"
done

echo "== 5. static threshold column"
python3 static.py arp_mitm os_scan ssdp_flood ssl_renegotiation syn_dos video_injection | tee results/static.json

echo "== 6. the detector, one capture, 12,000 rows"
python3 kitsune_detect.py --csv "$DIR/active_wiretap_dataset.csv.gz" --start 100000 --max-rows 112000 | tail -3

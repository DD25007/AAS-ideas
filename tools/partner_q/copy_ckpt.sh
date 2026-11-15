#!/usr/bin/env bash
# Phase Q backup: a finished run's checkpoint_50, per-epoch label files (state_save/epoch*_labels_pre|post|dbscan_raw .npy, cycle*_meta.json, cycle*_pairs.npy), final features -> /storage/dd25007/phaseQ_ckpt/<name>/
# (NOT the resume files).  Rule: check `df` first, skip if < 50 GB free on /storage.  Appends "name,status,bytes,avail_GB_before,df_line" to /bhallukah/dd25007/phaseQ/copy_log.csv.   copy_ckpt.sh <name> <run dir>
NAME=$1; RUN=$2; DEST=/storage/dd25007/phaseQ_ckpt/$NAME; LOG=/bhallukah/dd25007/phaseQ/copy_log.csv
AVAIL_KB=$(df --output=avail -k /storage | tail -n 1 | tr -d ' '); AVAIL_GB=$((AVAIL_KB/1024/1024)); DF=$(df -h /storage | tail -n 1 | tr -s ' ' ' ')
if [ "$AVAIL_GB" -lt 50 ]; then echo "$NAME,SKIPPED_LT_50GB,0,$AVAIL_GB,$DF" >> $LOG; exit 0; fi
mkdir -p $DEST/labels || { echo "$NAME,MKDIR_FAILED,0,$AVAIL_GB,$DF" >> $LOG; exit 0; }
cp $RUN/logs/checkpoint_50.pth.tar $DEST/ && cp $RUN/state_save/epoch*_labels_pre.npy $RUN/state_save/epoch*_labels_post.npy $RUN/state_save/epoch*_dbscan_raw.npy $RUN/state_save/cycle*_meta.json $RUN/state_save/cycle*_pairs.npy $DEST/labels/ && cp $RUN/feats_$NAME.npz $DEST/
ST=$?; B=$(du -sb $DEST | cut -f1); echo "$NAME,$([ $ST -eq 0 ] && echo COPIED || echo PARTIAL),$B,$AVAIL_GB,$DF" >> $LOG; exit 0

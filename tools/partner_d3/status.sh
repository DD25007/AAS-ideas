#!/usr/bin/env bash
# usage: tools/partner_d3/status.sh [runs_root]  -- per arm and seed of the D3 runs: epoch, last AL cycle, consumed_total, GPU, alive?
R=${1:-/bhallukah/dd25007/phaseD3/runs}
for arm in M_B M_DINO; do
  echo "== $arm"
  sed 's#^R=.*#R='$R/$arm'#' /storage/dd25007/AAS-ideas/tools/partner_d2/status.sh > /tmp/status_d3_$$.sh
  bash /tmp/status_d3_$$.sh; rm -f /tmp/status_d3_$$.sh
done

set -eu
for n in 1 2 3 4 5; do
  if ((n%2)); then order='rust python'; else order='python rust'; fi
  for v in $order; do
    py=base/bin/python
    if [ "$v" = rust ]; then py=reader/.venv/bin/python; fi
    "$py" cpu.py "$v" > "$v-$n.log"
    cp "$v.json" "$v-$n.json"
  done
  echo "Round $n completed ($order)"
done
base/bin/python summary.py

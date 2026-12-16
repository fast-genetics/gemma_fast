set -e
export LC_ALL=C TZ=UTC
for n in 1 2; do
  mkdir pilot$n
  cd pilot$n
  ln -s /input data
  for args in "-bfile data/panel -gk 1 -o pk" "-g data/dosage.g.gz -p data/panel.p -a data/panel.a -lm 4 -o lm" "-bfile data/panel -k output/pk.cXX.txt -lmm 4 -c data/panel.c -o uni" "-bfile data/panel -k output/pk.cXX.txt -lmm 4 -n 1 2 5 -crt -o mv"; do
    name=${args##* }
    echo "$n $name $(date +%s.%N)"
    gemma $args >$name.stdout 2>$name.stderr || echo $? >$name.status
  done
  cd ..
done
echo "End $(date +%s.%N)"

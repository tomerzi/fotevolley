#!/bin/bash
# Five parts of the short Design v12 match film, each small enough (<11.2 MB) to live inside its own report page.
M=scripts/video/design_v12/cache/match; O=coach_analysis/video/parts; mkdir -p $O
part() { n=$1; a=$2; b=$3; L=$O/list$n.txt; : > $L
  for i in $(seq $a $b); do [ -s $M/p$i.short.mp4 ] && echo "file '$PWD/$M/p$i.short.mp4'" >> $L; done
  ffmpeg -v error -y -f concat -safe 0 -i $L -c copy $O/raw$n.mp4
  D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $O/raw$n.mp4)
  BR=$(python3 -c "print(min(600,int(11.0e6*8/$D/1000)))")
  cd $O; ffmpeg -v error -y -i raw$n.mp4 -c:v libx264 -preset slow -b:v ${BR}k -pass 1 -passlogfile pl$n -an -f null /dev/null
  ffmpeg -v error -y -i raw$n.mp4 -c:v libx264 -preset slow -b:v ${BR}k -pass 2 -passlogfile pl$n -pix_fmt yuv420p -movflags +faststart -an part$n.mp4
  rm -f raw$n.mp4 pl$n* list$n.txt; cd - >/dev/null; echo "part $n $a-$b ${BR}k $(stat -c %s $O/part$n.mp4)"; }
part 1 1 16 & part 2 17 27 & part 3 28 36 & part 4 37 48 & part 5 49 60 & wait

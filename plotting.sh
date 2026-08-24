#!/bin/bash

CSV_FILE="results.csv"
LOG_FILES="outputs/src_*.out"

rm -f $CSV_FILE

echo "P,N,time" > $CSV_FILE

echo "Extracting timing data from $LOG_FILES..."

awk '
/^--- P=/ {
    gsub(/[^0-9]/, " ", $0)
    p = $1
    n = $2
}
/^[0-9]+\.[0-9]+$/ {
    if (p != "" && n != "") {
        print p "," n "," $1
        
        p = ""
        n = ""
    }
}
' $LOG_FILES >> $CSV_FILE

echo "Data extraction complete. Output saved to $CSV_FILE."
echo "Generating plot..."

python3 plotting.py

echo "Done."
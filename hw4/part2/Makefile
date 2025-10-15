.PHONY: main copy run clean

N=4
DATA=/home/.grade/HW4/data-set/data1_1

main:
	mpicxx main.cc func.cc -O3 -Wall -o matmul
copy:
	parallel-scp -h ../hosts -r ~/hw4 ~
run:
	make main
	$(MAKE) copy
	mpirun -np $(N) --hostfile hosts matmul < $(DATA)
	#diff /tmp/$(N).out `echo "/home/.grade/HW4/data-set/ans"`echo '/home/.grade/HW4/data-set/data1_1' | awk -F'/' '{print $6}' | cut -c 5-``
clean:
	rm -f matmul

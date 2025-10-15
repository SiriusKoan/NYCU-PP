.PHONY: compile run time

compile:
	g++ -O3 -std=c++17 -mavx2 pi.cpp -o pi.out -lpthread

run: compile
	./pi.out

time: compile
	time ./pi.out

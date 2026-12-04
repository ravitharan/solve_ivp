
CFLAGS = -O2 -g -MD -march=skylake -Wall
LDLIBS = -lm

run_llc_r_load : rk45.o run_llc_r_load.o mpy_format.o
	$(CC) -o $@ $^ $(LDLIBS)
	objdump -M intel -d $@ > $@.lst 

clean :
	rm -f *.o run_llc_r_load

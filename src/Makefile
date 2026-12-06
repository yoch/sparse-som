BUILDDIR=../build
CXX?=g++

all: mk-som mk-bsom

build:
	mkdir -p $(BUILDDIR)

mk-som: build
	make -C som/ all

mk-bsom: build
	make -C bsom/ all

debug: build
	make -C som/ debug
	make -C bsom/ debug

# native tests (tiny IO buffers, so that codebooks span several blocks)
test: all
	$(CXX) --std=c++11 -Wall -Wextra -Wno-unknown-pragmas -ffp-contract=off -O1 -DSOM_IO_BUFSIZE=4 -DSOM_PROJ_IO_CHUNK=10 \
		tests/test_native.cpp data.cpp som.cpp bsom.cpp -o $(BUILDDIR)/test-native
	cd $(BUILDDIR) && ./test-native
	# again with tiny tiles: codebooks transposed in place, BMU search by tiles
	$(CXX) --std=c++11 -Wall -Wextra -Wno-unknown-pragmas -ffp-contract=off -O1 -DSOM_IO_BUFSIZE=4 -DSOM_PROJ_IO_CHUNK=10 \
		-DSOM_TILE_BYTES=256 tests/test_native.cpp data.cpp som.cpp bsom.cpp -o $(BUILDDIR)/test-native-tiles
	cd $(BUILDDIR) && ./test-native-tiles
	sh tests/test_cli.sh $(BUILDDIR)

clean:
	make -C som/ clean
	make -C bsom/ clean

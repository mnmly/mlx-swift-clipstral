# Build / test / bench. xcodebuild (not `swift build`) so MLX's Metal shaders are compiled.
#
#   make run ARGS='search -q "text:a gothic cathedral" photos/*.jpg'
#   make test            (generates parity fixtures on first run; needs uv)
#   make bench           (Swift) / make bench-torch (PyTorch MPS reference)
#   make docs | docs-preview | docs-publish

CLI_SCHEME     ?= clipstral
PACKAGE_SCHEME ?= mlx-swift-clipstral-Package
CONFIG   ?= Release
DERIVED  ?= .xcdd-rel
ARGS     ?= --help
PRODUCTS := $(DERIVED)/Build/Products/$(CONFIG)
XCODEBUILD = xcodebuild -configuration $(CONFIG) -destination 'platform=macOS,arch=arm64' -derivedDataPath $(DERIVED)

.PHONY: all build run bench bench-torch test fixtures docs docs-preview docs-publish clean

all: build

build:
	$(XCODEBUILD) -scheme $(CLI_SCHEME) build -quiet

run: build
	$(PRODUCTS)/$(CLI_SCHEME) $(ARGS)

bench: build
	$(PRODUCTS)/$(CLI_SCHEME) bench

bench-torch:
	cd Tools && uv run bench_torch.py

# Parity fixtures are generated (not checked in) from the upstream PyTorch remote code.
FIXTURES := Tests/Fixtures/index.json

$(FIXTURES):
	cd Tools && uv run gen_fixtures.py

test: $(FIXTURES)
	xcodebuild -scheme $(PACKAGE_SCHEME) -destination 'platform=macOS,arch=arm64' -derivedDataPath .xcdd test

fixtures:
	cd Tools && uv run gen_fixtures.py

# DocC: built locally and pushed to the gh-pages branch (no CI).
docs:
	Scripts/build_docs.sh

docs-preview:
	Scripts/build_docs.sh preview

docs-publish: docs
	Scripts/publish_docs.sh

clean:
	rm -rf $(DERIVED) .xcdd

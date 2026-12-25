# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-fixfold-output-exception
# fixfold: ONNX models -> fixed-point hardware (Clash -> VHDL/Verilog) and C. Design: docs/design.md.
#
# `make help` (the default) lists the targets: every rule with a `## description`.

.DEFAULT_GOAL := help

# Settings of this machine, e.g. CROSS_CC = /path/to/aarch64-none-linux-gnu-gcc (git-ignored)
-include local.mk

# Test models (tests/models/README.md). Committed: the trained MNIST networks, a CNN (0x99f60646)
# and an MLP (0xcaf88a6b), with the golden file of the MLP (23 MNIST test images). Made by
# scripts/test_models.py into TM_DIR: models with random weights, the MLP's operator variants.
MODELS_DIR = tests/models
TM_DIR     = build/models
CNN_ONNX   = $(MODELS_DIR)/mnist_cnn.onnx
CNN_GOLDEN = build/cnn_golden.txt
MLP_ONNX   = $(MODELS_DIR)/mnist_mlp.onnx
MLP_GOLDEN = $(MODELS_DIR)/mnist_golden.txt
# Defaults: the CNN with --simd 9,8,1 (the fold that runs on the DE25-Nano), its golden file
# computed by the reference model from the MLP golden file's inputs. check-model defaults to the
# MLP. ONNX=, GEN_ARGS= and GOLDEN= on the command line override all of this.
ifeq ($(origin ONNX),undefined)
ONNX = $(CNN_ONNX)
check-model: ONNX = $(MLP_ONNX)
endif
ifeq ($(origin GEN_ARGS),undefined)
GEN_ARGS = $(if $(filter $(CNN_ONNX),$(ONNX)),--simd 9$(comma)8$(comma)1)
endif
ifeq ($(origin GOLDEN),undefined)
GOLDEN = $(if $(filter $(CNN_ONNX),$(ONNX)),$(CNN_GOLDEN),$(MLP_GOLDEN))
endif
comma := ,
GEN_DIR  ?= build/gen
# top level: net (stream ports, entity net) or nncore (Avalon-MM register map, entity nn_core; docs/formats.md)
TOP      ?= net
TOP_MOD   = $(if $(filter nncore,$(TOP)),NNCore,Net)
TOP_ENT   = $(if $(filter nncore,$(TOP)),nn_core,net)
GOLDEN_VECTORS ?=

RUN   = cabal run -v0 fixfold --
# fixfold's own sources: files that fixfold writes (golden files) depend on them, so they are made
# anew when the reference model changes
FIXFOLD_SRC = fixfold.cabal $(wildcard app/*.hs src/*/*.hs)
CLASH = cd clash && cabal exec -v0 -- "$$(cabal list-bin -v0 exe:clash)"

# GHC with the extensions of clash/fixfold-blocks.cabal (for programs that
# use generated modules and so cannot be cabal components)
CLASH_EXTS = BinaryLiterals ConstraintKinds DataKinds DeriveAnyClass DeriveGeneric \
             DeriveLift FlexibleContexts KindSignatures NoStarIsType ScopedTypeVariables \
             TemplateHaskell TupleSections TypeApplications TypeFamilies TypeOperators
GHC_CLASH = cd clash && cabal exec -v0 -- ghc -O1 -Wall $(addprefix -X,$(CLASH_EXTS))

.PHONY: help build test example-vhdl generate gen-vhdl golden golden-avalon colour-test group-test wide-test shift-test gates-test c-test c-avr-test c-install-test uno-camera uno-camera-test pi-webcam pi-webcam-test check-core check-model ref-check ref-check-bits bits-test inspect inspect-all clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

build: ## Build everything: cabal build all (fixfold + clash/ block library)
	cabal build -v0 all

test: ## Simulation tests of the Clash blocks (clash/tests)
	cabal test -v0 blocks-test --test-show-details=direct

EXAMPLES := $(basename $(notdir $(wildcard clash/examples/*.hs)))

example-vhdl: ## Clash -> build/vhdl/<Example>.topEntity for clash/examples/*.hs (synthesis check)
	cd clash && cabal build -v0 exe:clash
	@for e in $(EXAMPLES); do \
	  rm -rf build/vhdl/$$e.topEntity; \
	  echo "== $$e"; \
	  ( $(CLASH) --vhdl -isrc examples/$$e.hs -fclash-hdldir ../build/vhdl ) || exit 1; \
	done

generate: build $(ONNX) ## ONNX -> build/gen/Net.hs + ROM files (GEN_ARGS, e.g. --pe 16,10 --in-beat 4)
	$(RUN) generate $(ONNX) --out $(GEN_DIR) --top $(TOP) $(GEN_ARGS)

gen-vhdl: generate ## Run generate, then Clash -> build/vhdl/<Net|NNCore>.topEntity (TOP=net|nncore)
	cd clash && cabal build -v0 exe:clash
	rm -rf build/vhdl/$(TOP_MOD).topEntity
	$(CLASH) --vhdl -isrc -i$(abspath $(GEN_DIR)) $(abspath $(GEN_DIR))/$(TOP_MOD).hs -fclash-hdldir ../build/vhdl

check-core: gen-vhdl ## Quartus synth/fit/timing of the generated design alone (Agilex 5, 100 MHz; TOP=net|nncore) -> build/core_check
	./quartus/check_core.sh build/vhdl/$(TOP_MOD).topEntity $(TOP_ENT) build/core_check

# Python environment of the tests (pyproject.toml; uv creates .venv on first use)
PY = uv run -q python -W ignore::DeprecationWarning

# The MLP's operator variants (ok_*: same golden vectors, bad_*: must be rejected)
VARIANTS_DIR = $(TM_DIR)/variants
VARIANTS = $(wildcard $(VARIANTS_DIR)/*.onnx)
variants = $(foreach m,$(VARIANTS),$(if $(filter $(1)_%,$(notdir $(m))),$(m)))

$(VARIANTS_DIR)/.done: $(MLP_ONNX) $(MLP_GOLDEN) scripts/test_models.py
	$(PY) scripts/test_models.py variants $(MLP_ONNX) $(MLP_GOLDEN) $(VARIANTS_DIR)
	touch $@

check-model: build $(ONNX) $(VARIANTS_DIR)/.done ## Importer + quantization (Gen.Quant.forward, no Clash) against GOLDEN; also the MLP's ONNX variants
	$(RUN) check $(ONNX) $(GOLDEN)
	@for m in $(call variants,ok); do \
	  printf '%-24s ' "$$(basename $$m)"; $(RUN) check $$m $(GOLDEN) | tail -1 | grep -x PASS || exit 1; done
	@for m in $(call variants,bad); do \
	  printf '%-24s ' "$$(basename $$m)"; \
	  if $(RUN) check $$m $(GOLDEN) >/dev/null 2>&1; then echo "accepted, but must be rejected"; exit 1; else echo rejected; fi; done

# The CNN's golden file: the reference model (fixfold golden) on the MLP golden file's inputs
$(CNN_GOLDEN): $(CNN_ONNX) $(MLP_GOLDEN) $(FIXFOLD_SRC) | build
	mkdir -p $(dir $@)
	$(RUN) golden $(CNN_ONNX) $(MLP_GOLDEN) --out $@

golden: generate $(GOLDEN) ## Simulate the generated Net.hs against GOLDEN (GOLDEN_VECTORS=N)
	mkdir -p build/golden
	$(GHC_CLASH) -isrc -itests -i$(abspath $(GEN_DIR)) -outputdir ../build/golden/obj \
	  -o ../build/golden/golden-test tests/Golden.hs
	build/golden/golden-test $(GOLDEN) $(GOLDEN_VECTORS)

golden-avalon: TOP = nncore
golden-avalon: generate $(GOLDEN) ## Bus-level golden test of the generated NNCore.hs (Avalon-MM register map)
	mkdir -p build/golden
	$(GHC_CLASH) -isrc -itests -i$(abspath $(GEN_DIR)) -outputdir ../build/golden/obj-avalon \
	  -o ../build/golden/golden-avalon tests/GoldenAvalon.hs
	build/golden/golden-avalon $(GOLDEN) $(GOLDEN_VECTORS)

# ---- Test models with random weights (scripts/test_models.py) ----
# c1 3x16x16 pad 1, c2 3x15x15 5x5 pad 2 with crop, c1_same = c1 with auto_pad SAME_UPPER,
# l18 / l32 (a small colour CNN on 18x18 / 32x32), leaky3 / sigmoid / tanh (784-64-10 MLPs), sigout (a
# sigmoid on the outputs), dw / gc / dct (depthwise and grouped convolutions, group-test), gp, gq (as gc,
# on an even size, wide-test), sa (weights of two powers of two, shift-test). Golden files:
# fixfold's reference model on the script's input vectors; ref-check compares every golden
# file with the script's independent numpy integer model.
TM_RANDOM = c1 c2 c1_same l18 l32 leaky3 sigmoid tanh sigout dw gc dct gp gq sa

$(addprefix $(TM_DIR)/,$(addsuffix .onnx,$(TM_RANDOM))) &: scripts/test_models.py
	$(PY) scripts/test_models.py models $(TM_DIR)

$(TM_DIR)/golden_%.txt: $(TM_DIR)/%.onnx $(FIXFOLD_SRC) | build
	$(RUN) golden $< $(TM_DIR)/inputs_$*.txt --out $@ 2>/dev/null

# model:golden for ref-check
REF_MODELS = $(foreach m,$(TM_RANDOM),$(TM_DIR)/$(m).onnx:$(TM_DIR)/golden_$(m).txt) \
             $(MLP_ONNX):$(MLP_GOLDEN) $(CNN_ONNX):$(CNN_GOLDEN)

ref-check: build $(addprefix $(TM_DIR)/golden_,$(addsuffix .txt,$(TM_RANDOM))) $(CNN_GOLDEN) ## Every test model's golden file against the independent numpy integer model (and onnxruntime in float)
	@for e in $(REF_MODELS); do $(PY) scripts/test_models.py check $${e%%:*} $${e#*:} || exit 1; done
	@echo "ref-check: PASS"

# Narrower formats (fixfold check/golden --bits B --frac F): per model and BITS:FRAC, the golden file's
# inputs narrowed to the format, the reference model's golden file on them (always made anew, into
# build/bits), then the numpy integer model against it. Q4.4 and Q5.3 saturate inside the networks.
REF_FORMATS = 8:4 8:3 12:6 16:12

ref-check-bits: build $(addprefix $(TM_DIR)/golden_,$(addsuffix .txt,$(TM_RANDOM))) $(CNN_GOLDEN) ## ref-check in the formats REF_FORMATS (BITS:FRAC; --bits, docs/formats.md)
	@mkdir -p build/bits
	@for e in $(REF_MODELS); do m=$${e%%:*}; g=$${e#*:}; n=$$(basename $$m .onnx); \
	  for q in $(REF_FORMATS); do b=$${q%%:*}; f=$${q#*:}; \
	    $(PY) scripts/test_models.py narrow $$g build/bits/in_$${n}_$$b-$$f.txt $$b $$f || exit 1; \
	    $(RUN) golden $$m build/bits/in_$${n}_$$b-$$f.txt --bits $$b --frac $$f --out build/bits/golden_$${n}_$$b-$$f.txt 2>/dev/null || exit 1; \
	    $(PY) scripts/test_models.py check $$m build/bits/golden_$${n}_$$b-$$f.txt || exit 1; \
	  done; done
	@echo "ref-check-bits: PASS"

# The generated hardware with values narrower than 16 bits (generate --bits): make golden and
# golden-avalon per run model:BITS-FRAC:simd ("-" = default folds), against the golden files of
# ref-check-bits. sigout: a table activation on the 16-bit outputs.
BITS_RUNS = mnist_mlp:8-4:- mnist_cnn:8-4:9,8,1 c2:8-4:25,6,1 sigout:8-4:- l18:8-3:- dct:8-4:9,9,3,1

bits-test: ref-check-bits ## The generated hardware in narrower formats (BITS_RUNS): make golden and golden-avalon
	@for r in $(BITS_RUNS); do \
	  m=$${r%%:*}; rest=$${r#*:}; q=$${rest%%:*}; s=$${rest#*:}; b=$${q%%-*}; f=$${q#*-}; \
	  onnx=$$(case $$m in mnist_*) echo $(MODELS_DIR)/$$m.onnx;; *) echo $(TM_DIR)/$$m.onnx;; esac); \
	  a="--bits $$b --frac $$f$$([ "$$s" = - ] || echo " --simd $$s")"; \
	  echo "== $$m, $$a"; \
	  for t in golden golden-avalon; do \
	    log=build/bits/log-$$m-$$q-$$t.txt; \
	    if $(MAKE) -s --no-print-directory $$t ONNX=$$onnx GOLDEN=build/bits/golden_$${m}_$$q.txt \
	         GEN_DIR=build/gen-bits GEN_ARGS="$$a" > $$log 2>&1; \
	    then grep -E '^(no stalls|random stalls|cycle counts|plain|bus gaps|START while)' $$log | sed 's/^/  /'; \
	    else tail -20 $$log; echo "FAIL ($$log)"; exit 1; fi; \
	  done; \
	done
	@echo "bits-test: PASS"

# ---- Colour input and Conv padding (docs/design.md, "Convolutions") ----
# Each run is model:simd ("-" = default folds).
COLOUR_DIR  = $(TM_DIR)
COLOUR_RUNS = c1:- c1:9,4,1 c2:- c2:25,6,1

colour-test: $(addprefix $(COLOUR_DIR)/golden_,c1.txt c2.txt c1_same.txt) ## Colour input + padding: reference model vs numpy/onnxruntime, then make golden and golden-avalon per COLOUR_RUNS
	@for m in c1 c2 c1_same; do $(PY) scripts/test_models.py check $(COLOUR_DIR)/$$m.onnx $(COLOUR_DIR)/golden_$$m.txt || exit 1; done
	@if [ "$$(grep '^hash' $(COLOUR_DIR)/golden_c1.txt)" = "$$(grep '^hash' $(COLOUR_DIR)/golden_c1_same.txt)" ]; 	  then echo "c1_same: same hash as c1 (auto_pad SAME_UPPER = pads 1)"; 	  else echo "c1_same: another hash than c1"; exit 1; fi
	@for r in $(COLOUR_RUNS); do 	  m=$${r%%:*}; s=$${r#*:}; a=$$([ "$$s" = - ] || echo "--simd $$s"); 	  echo "== $$m, $${a:-default folds}"; 	  for t in golden golden-avalon; do 	    log=$(COLOUR_DIR)/log-$$m-$$s-$$t.txt; 	    if $(MAKE) -s --no-print-directory $$t ONNX=$(COLOUR_DIR)/$$m.onnx GOLDEN=$(COLOUR_DIR)/golden_$$m.txt 	         GEN_DIR=build/gen-colour GEN_ARGS="$$a" > $$log 2>&1; 	    then grep -E '^(no stalls|random stalls|cycle counts|plain|bus gaps|START while)' $$log | sed 's/^/  /'; 	    else tail -20 $$log; echo "FAIL ($$log)"; exit 1; fi; 	  done; 	done
	@echo "colour-test: PASS"

# ---- Grouped and depthwise convolutions (Blocks.Grouped; docs/design.md, "Convolutions") ----
# Each run is model:simd ("-" = default folds). A grouped convolution's --simd divides the inputs
# of one output (k*k*C/G: 9 for the depthwise 3x3 of dw and dct, 27 and 9 in gc).
GROUP_RUNS = dw:- dw:9,6,1 gc:- gc:27,9,1 dct:- dct:9,9,3,1 dct:3,3,24,1

group-test: $(addprefix $(TM_DIR)/golden_,dw.txt gc.txt dct.txt) ## Grouped / depthwise convolutions: reference model vs numpy/onnxruntime, then make golden and golden-avalon per GROUP_RUNS
	@for m in dw gc dct; do $(PY) scripts/test_models.py check $(TM_DIR)/$$m.onnx $(TM_DIR)/golden_$$m.txt || exit 1; done
	@for r in $(GROUP_RUNS); do \
	  m=$${r%%:*}; s=$${r#*:}; a=$$([ "$$s" = - ] || echo "--simd $$s"); \
	  echo "== $$m, $${a:-default folds}"; \
	  for t in golden golden-avalon; do \
	    log=$(TM_DIR)/log-$$m-$$s-$$t.txt; \
	    if $(MAKE) -s --no-print-directory $$t ONNX=$(TM_DIR)/$$m.onnx GOLDEN=$(TM_DIR)/golden_$$m.txt \
	         GEN_DIR=build/gen-group GEN_ARGS="$$a" > $$log 2>&1; \
	    then grep -E '^(no stalls|random stalls|cycle counts|plain|bus gaps|START while)' $$log | sed 's/^/  /'; \
	    else tail -20 $$log; echo "FAIL ($$log)"; exit 1; fi; \
	  done; \
	done
	@echo "group-test: PASS"

# ---- Several pixels per beat (--in-beat 2 or 4 * channels, Blocks.Wide; docs/design.md, "Convolutions") ----
# Each run is model:in-beat:pe:simd. cnn and dct have one channel, gp and gq six (a grouped first
# convolution); the second run of cnn and gp folds the first convolution (collect inside lanes).
WIDE_RUNS = cnn:2:8,16,10:9,8,1 cnn:2:4,16,10:3,8,1 gp:12:4,8,5:27,9,1 gp:12:2,8,5:9,3,1 dct:2:8,24,16,10:9,9,3,1 \
            cnn:4:8,16,10:9,8,4 cnn:4:4,16,10:3,8,1 gq:24:4,8,5:27,9,1 gq:24:2,8,5:9,3,1 dct:4:8,24,16,10:9,9,12,4

wide-test: $(CNN_GOLDEN) $(addprefix $(TM_DIR)/golden_,gp.txt gq.txt dct.txt) ## Several pixels per beat: make golden and golden-avalon per WIDE_RUNS, and the networks it must reject
	@for m in gp gq; do $(PY) scripts/test_models.py check $(TM_DIR)/$$m.onnx $(TM_DIR)/golden_$$m.txt || exit 1; done
	@mkdir -p build/wide
	@for r in $(WIDE_RUNS); do \
	  set -- $$(echo $$r | tr : ' '); a="--in-beat $$2 --pe $$3 --simd $$4"; \
	  case $$1 in cnn) o=$(CNN_ONNX); g=$(CNN_GOLDEN);; *) o=$(TM_DIR)/$$1.onnx; g=$(TM_DIR)/golden_$$1.txt;; esac; \
	  echo "== $$1, $$a"; \
	  for t in golden golden-avalon; do \
	    log=build/wide/log-$$1-$$2-$$4-$$t.txt; \
	    if $(MAKE) -s --no-print-directory $$t ONNX=$$o GOLDEN=$$g GEN_DIR=build/gen-wide GEN_ARGS="$$a" > $$log 2>&1; \
	    then grep -E '^(no stalls|random stalls|cycle counts|plain|bus gaps|START while)' $$log | sed 's/^/  /'; \
	    else tail -20 $$log; echo "FAIL ($$log)"; exit 1; fi; \
	  done; \
	done
	@for r in c1:6 gc:12 gp:24; do \
	  if $(RUN) generate $(TM_DIR)/$${r%%:*}.onnx --in-beat $${r#*:} --out build/wide/rejected > /dev/null 2>&1; \
	  then echo "$$r accepted, but must be rejected"; exit 1; else echo "$$r rejected"; fi; done
	@echo "wide-test: PASS"

# ---- Shifts and adders instead of multipliers (--shift-add, Blocks.Dense.denseShiftB) ----
# Each run of the model sa is bits:frac:in-beat:simd:N ("-" = default folds; N: layers with at most N
# weight words have them in the logic, 0 = all in ROMs). The outputs alone would not show an option
# without effect, so the generated Net.hs must not import a layer with multipliers either.
SHIFT_DIR  = build/shift-test
SHIFT_RUNS = 16:8:3:-:4 16:8:3:9,3,2:0 8:4:3:-:4 8:4:6:27,9,8:0 8:4:12:27,9,1:4

shift-test: build $(TM_DIR)/sa.onnx $(TM_DIR)/c1.onnx $(TM_DIR)/dw.onnx ## Shifts and adders (--shift-add): make golden and golden-avalon per SHIFT_RUNS, and the networks it must reject
	@mkdir -p $(SHIFT_DIR)
	@for r in $(SHIFT_RUNS); do \
	  set -- $$(echo $$r | tr : ' '); d=$(SHIFT_DIR); q=$$1-$$2; \
	  a="--bits $$1 --frac $$2 --in-beat $$3$$([ "$$4" = - ] || echo " --simd $$4") --shift-add $$5"; \
	  $(PY) scripts/test_models.py narrow $(TM_DIR)/inputs_sa.txt $$d/in_$$q.txt $$1 $$2 || exit 1; \
	  $(RUN) golden $(TM_DIR)/sa.onnx $$d/in_$$q.txt --bits $$1 --frac $$2 --out $$d/golden_$$q.txt 2>/dev/null || exit 1; \
	  $(PY) scripts/test_models.py check $(TM_DIR)/sa.onnx $$d/golden_$$q.txt || exit 1; \
	  echo "== sa, $$a"; \
	  for t in golden golden-avalon; do \
	    log=$$d/log-$$q-$$3-$$4-$$5-$$t.txt; \
	    if $(MAKE) -s --no-print-directory $$t ONNX=$(TM_DIR)/sa.onnx GOLDEN=$$d/golden_$$q.txt \
	         GEN_DIR=build/gen-shift GEN_ARGS="$$a" > $$log 2>&1; \
	    then grep -E '^(no stalls|random stalls|cycle counts|plain|bus gaps|START while|overlap|packed)' $$log | sed 's/^/  /'; \
	    else tail -20 $$log; echo "FAIL ($$log)"; exit 1; fi; \
	    if ! grep -q '^import Blocks.Dense (denseShiftB)' build/gen-shift/Net.hs || grep -qE '\b(dense|denseB|grouped|groupedB) @' build/gen-shift/Net.hs; \
	    then echo "FAIL: build/gen-shift/Net.hs has a layer with multipliers"; exit 1; fi; \
	  done; \
	done
	@for r in "c1:not a sum of two terms" "dw:grouped convolution with weights other than"; do \
	  m=$${r%%:*}; log=$(SHIFT_DIR)/rejected-$$m.txt; \
	  if $(RUN) generate $(TM_DIR)/$$m.onnx --shift-add --out $(SHIFT_DIR)/rejected > $$log 2>&1; \
	  then echo "$$m accepted, but must be rejected"; exit 1; fi; \
	  grep -q -e "--shift-add: .*$${r#*:}" $$log || { cat $$log; echo "$$m rejected for another reason"; exit 1; }; \
	  echo "$$m rejected"; done
	@$(PY) scripts/gates_onnx.py models $(SHIFT_DIR)/gates > /dev/null
	@if $(RUN) generate $(SHIFT_DIR)/gates/g1.onnx --bits 8 --frac 7 --shift-add --cycles 1,1 --out $(SHIFT_DIR)/rejected > $(SHIFT_DIR)/rejected-g1.txt 2>&1; \
	then echo "g1 (gate network) accepted with --shift-add, but must be rejected"; exit 1; fi; \
	grep -q -e "--shift-add do not apply" $(SHIFT_DIR)/rejected-g1.txt || { cat $(SHIFT_DIR)/rejected-g1.txt; exit 1; }; echo "g1 rejected"
	@echo "shift-test: PASS"

# ---- The C target (Gen.C; docs/design.md, "C target") ----
# Each model: fixfold c, then tests/c/check.c with the generated net.c against a golden file,
# natively (CC) and for aarch64 (CROSS_CC, run under QEMU; skipped if either is missing).
# Entries are name:model:golden; ref-check (a prerequisite) has compared every golden file with
# the numpy integer model.
C_DIR    = build/c
C_MODELS = $(foreach m,c1 c2 l18 l32 dw gc dct,$(m):$(TM_DIR)/$(m).onnx:$(TM_DIR)/golden_$(m).txt) \
           cnn:$(CNN_ONNX):$(CNN_GOLDEN) \
           mlp:$(MLP_ONNX):$(MLP_GOLDEN) \
           $(foreach m,leaky3 sigmoid tanh,$(m):$(TM_DIR)/$(m).onnx:$(TM_DIR)/golden_$(m).txt) \
           $(C_MODELS_BITS)
# streamed (fixfold c --stream, NAME_row): the networks with convolutions, in 16 bits and narrower
C_STREAM_MODELS = $(foreach m,c1 c2 c1_same l18 l32 dw gc dct,$(m)_st:$(TM_DIR)/$(m).onnx:$(TM_DIR)/golden_$(m).txt) \
                  cnn_st:$(CNN_ONNX):$(CNN_GOLDEN) \
                  $(foreach m,mnist_cnn c2,$(m)_q44_st:$(call tm_onnx,$(m)):build/bits/golden_$(m)_8-4.txt) \
                  l18_q53_st:$(TM_DIR)/l18.onnx:build/bits/golden_l18_8-3.txt
# other formats: golden files of ref-check-bits (Q4.4: the MNIST networks, padding and crop,
# LeakyReLU and a table; Q5.3: a CNN; the MNIST MLP in Q4.12: dense layers whose sums need int64,
# as the convolutions of the MNIST CNN in Q8.8)
C_MODELS_BITS = $(foreach m,mnist_mlp mnist_cnn c2 leaky3 sigmoid,$(m)_q44:$(call tm_onnx,$(m)):build/bits/golden_$(m)_8-4.txt) \
                l18_q53:$(TM_DIR)/l18.onnx:build/bits/golden_l18_8-3.txt \
                mnist_mlp_q412:$(MODELS_DIR)/mnist_mlp.onnx:build/bits/golden_mnist_mlp_16-12.txt
tm_onnx = $(if $(filter mnist_%,$(1)),$(MODELS_DIR)/$(1).onnx,$(TM_DIR)/$(1).onnx)
CC       ?= cc
CROSS_CC ?= $(firstword $(shell command -v aarch64-none-linux-gnu-gcc aarch64-linux-gnu-gcc 2>/dev/null))
QEMU     ?= $(firstword $(shell command -v qemu-aarch64-static qemu-aarch64 2>/dev/null))
# the C++ check (net.h from C++) only if make's CXX (default g++) exists
CXX_FOUND = $(shell command -v $(firstword $(CXX)) 2>/dev/null)

c-test: build ref-check ref-check-bits ## Generated C (fixfold c) against golden files, native, from C++ (CXX) and aarch64 under QEMU (CROSS_CC, QEMU)
	@if [ -n "$(CROSS_CC)" ] && [ -n "$(QEMU)" ]; then echo "aarch64: $(CROSS_CC) under $(QEMU)"; \
	else echo "aarch64: SKIPPED (CROSS_CC='$(CROSS_CC)' QEMU='$(QEMU)': set both to test on aarch64)"; fi
	@if [ -n "$(CXX_FOUND)" ]; then echo "c++: $(CXX)"; else echo "c++: SKIPPED (CXX='$(CXX)' not found)"; fi
	@mkdir -p $(C_DIR); fail=0; for e in $(C_MODELS) $(C_STREAM_MODELS); do \
	  n=$${e%%:*}; r=$${e#*:}; m=$${r%%:*}; g=$${r#*:}; \
	  case $$n in *_st) a=--stream;; *) a=;; esac; \
	  RUN="$(RUN)" CC="$(CC)" CXX="$(if $(CXX_FOUND),$(CXX))" CROSS_CC="$(CROSS_CC)" QEMU="$(QEMU)" tests/c/run.sh $$n $$m $$g $(C_DIR) $$a || fail=1; \
	done; \
	if [ $$fail = 0 ]; then echo "c-test: PASS"; else echo "c-test: FAIL"; exit 1; fi

# Logic gate networks (docs/formats.md, section 6): random models with every gate type, name:frac:simd
# (--simd of the simulated design, - = default):in-beat (pixels per beat)
GATES_DIR = build/gates-test
GATES_RUNS = g1:7:-:1 g1:7:16:4 g1:7:-:2 g2:5:1:1 g3:2:8:1 g4:7:8:4

gates-test: build ## Logic gate networks: reference model vs ONNX Runtime, generated C and the simulated design against golden files
	$(PY) scripts/gates_onnx.py models $(GATES_DIR)
	@for r in $(GATES_RUNS); do \
	  m=$${r%%:*}; r=$${r#*:}; f=$${r%%:*}; r=$${r#*:}; s=$${r%%:*}; w=$${r#*:}; d=$(GATES_DIR); a="$$([ "$$s" = - ] || echo "--simd $$s") --in-beat $$w"; \
	  $(RUN) golden $$d/$$m.onnx $$d/inputs_$$m.txt --bits 8 --frac $$f --out $$d/golden_$$m.txt 2>/dev/null || exit 1; \
	  $(PY) scripts/gates_onnx.py check $$d/$$m.onnx $$d/golden_$$m.txt || exit 1; \
	  RUN="$(RUN)" CC="$(CC)" CXX="$(if $(CXX_FOUND),$(CXX))" CROSS_CC="$(CROSS_CC)" QEMU="$(QEMU)" tests/c/run.sh $$m $$d/$$m.onnx $$d/golden_$$m.txt $$d/c || exit 1; \
	  for t in golden golden-avalon; do l=$$d/log-$$m-$$s-$$w-$$t.txt; \
	    if $(MAKE) -s --no-print-directory $$t ONNX=$$d/$$m.onnx GOLDEN=$$d/golden_$$m.txt GEN_DIR=build/gen-gates GEN_ARGS="--bits 8 --frac $$f $$a" > $$l 2>&1; \
	    then grep -E '^(no stalls|random stalls|cycle counts|plain|bus gaps|START while|overlap|packed)' $$l | sed "s/^/$$m $$a  /"; \
	    else tail -20 $$l; echo "FAIL ($$l)"; exit 1; fi; done; \
	done; echo "gates-test: PASS"

# The generated C on an AVR (tests/c/avr): avr-gcc and libsimavr in a container (AVR_IMAGE, built
# from tests/c/avr/Containerfile on first use), 16 MHz, Timer1 cycle counts. Models that fit the
# ATmega2560's 8 KB of RAM: the MNIST CNN in Q4.4 (int8_t), c2 and l18 in 8 bits, c1 and c2 in
# 16 bits. Each entry is name:model:golden file.
AVR_IMAGE ?= localhost/fixfold-avr
AVR_MCU   ?= atmega2560
AVR_ARCH   = $(if $(filter aarch64 arm64,$(shell uname -m)),arm64,amd64)
C_AVR_MODELS = mnist_cnn_q44:$(MODELS_DIR)/mnist_cnn.onnx:build/bits/golden_mnist_cnn_8-4.txt \
               c2_q44:$(TM_DIR)/c2.onnx:build/bits/golden_c2_8-4.txt \
               l18_q53:$(TM_DIR)/l18.onnx:build/bits/golden_l18_8-3.txt \
               $(foreach m,c1 c2,$(m):$(TM_DIR)/$(m).onnx:$(TM_DIR)/golden_$(m).txt)
# streamed (--stream) on the ATmega328P of an Arduino Uno (32 KB of flash, 2 KB of RAM): the first
# AVR_UNO_VECTORS golden vectors only, as they go into flash too
AVR_UNO     ?= atmega328p
AVR_UNO_VECTORS = 6
C_AVR_STREAM = mnist_cnn_q44_st:$(MODELS_DIR)/mnist_cnn.onnx:build/bits/golden_mnist_cnn_8-4.txt \
               c2_q44_st:$(TM_DIR)/c2.onnx:build/bits/golden_c2_8-4.txt \
               l18_q53_st:$(TM_DIR)/l18.onnx:build/bits/golden_l18_8-3.txt \
               c1_st:$(TM_DIR)/c1.onnx:$(TM_DIR)/golden_c1.txt

c-avr-test: build ref-check ref-check-bits ## Generated C on an AVR (AVR_MCU, default atmega2560) in simavr, against golden files (podman)
	@command -v $(PODMAN) > /dev/null || { echo "c-avr-test: needs $(PODMAN)"; exit 1; }
	@$(PODMAN) image exists $(AVR_IMAGE) || $(PODMAN) build --arch $(AVR_ARCH) -t $(AVR_IMAGE) tests/c/avr
	@mkdir -p $(C_DIR)/avr
	@$(PODMAN) run --rm -v $(abspath tests/c/avr):/t:ro,Z -v $(abspath $(C_DIR)/avr):/w:Z $(AVR_IMAGE) \
	  gcc -O2 -Wall -Wextra -Werror -o /w/sim /t/sim.c -lsimavr -lelf
	@fail=0; for e in $(C_AVR_MODELS); do \
	  n=$${e%%:*}; r=$${e#*:}; m=$${r%%:*}; g=$${r#*:}; \
	  RUN="$(RUN)" PODMAN="$(PODMAN)" AVR_IMAGE="$(AVR_IMAGE)" tests/c/avr/run.sh $$n $$m $$g $(C_DIR)/avr $(AVR_MCU) || fail=1; \
	done; \
	for e in $(C_AVR_STREAM); do \
	  n=$${e%%:*}; r=$${e#*:}; m=$${r%%:*}; g=$${r#*:}; \
	  RUN="$(RUN)" PODMAN="$(PODMAN)" AVR_IMAGE="$(AVR_IMAGE)" GOLDEN_MAX=$(AVR_UNO_VECTORS) \
	    tests/c/avr/run.sh $$n $$m $$g $(C_DIR)/avr $(AVR_UNO) --stream || fail=1; \
	done; \
	if [ $$fail = 0 ]; then echo "c-avr-test: PASS"; else echo "c-avr-test: FAIL"; exit 1; fi

# examples/uno_camera: an Arduino Uno reads digits through an OV7670 camera with a FIFO; the MNIST
# CNN in Q4.4, streamed (uno-camera writes it into the sketch's folder). The test: the sketch's
# image preparation on synthetic frames, the sketch built for the Uno with Debian's Arduino core
# and run in simavr with a simulated camera (tests/c/uno_camera).
UNO_DIR = examples/uno_camera

uno-camera: build ## The Arduino sketch's network: examples/uno_camera/net.c, net.h, fixfold_ops.h
	@$(RUN) c $(CNN_ONNX) --bits 8 --frac 4 --stream --out $(UNO_DIR)

uno-camera-test: uno-camera $(CNN_GOLDEN) ## examples/uno_camera on synthetic frames, and built for an Uno in simavr with a simulated camera (podman)
	@command -v $(PODMAN) > /dev/null || { echo "uno-camera-test: needs $(PODMAN)"; exit 1; }
	@$(PODMAN) image exists $(AVR_IMAGE) && $(PODMAN) run --rm $(AVR_IMAGE) test -d /usr/share/arduino/hardware/arduino/avr/cores/arduino \
	  || $(PODMAN) build --arch $(AVR_ARCH) -t $(AVR_IMAGE) tests/c/avr
	@CC="$(CC)" PODMAN="$(PODMAN)" AVR_IMAGE="$(AVR_IMAGE)" tests/c/uno_camera/run.sh $(UNO_DIR) $(CNN_GOLDEN) build/uno_camera \
	  && echo "uno-camera-test: PASS" || { echo "uno-camera-test: FAIL"; exit 1; }

# examples/pi_webcam: digits through a USB webcam on a Raspberry Pi (or any Linux), with the same
# image preparation (examples/uno_camera/digit.c) and network as the Uno. pi-webcam gathers the
# sources in PI_SRC (to build on the Pi: cc -O2 -o pi_webcam *.c) and builds them here, and with
# CROSS_CC a static aarch64 binary that runs on a Pi as it is.
PI_OUT = build/pi_webcam
PI_SRC = $(PI_OUT)/src
PI_FLAGS = -std=c11 -O2 -Wall -Wextra -Werror

pi-webcam: build ## examples/pi_webcam: sources in build/pi_webcam/src, the program (and pi_webcam-aarch64 with CROSS_CC)
	@mkdir -p $(PI_SRC)
	@$(RUN) c $(CNN_ONNX) --bits 8 --frac 4 --stream --out $(PI_SRC) > $(PI_OUT)/fixfold.log
	@cp examples/pi_webcam/pi_webcam.c examples/pi_webcam/frame.c examples/pi_webcam/frame.h \
	  $(UNO_DIR)/digit.c $(UNO_DIR)/digit.h $(PI_SRC)/
	@$(CC) $(PI_FLAGS) -o $(PI_OUT)/pi_webcam $(PI_SRC)/*.c
	@if [ -n "$(CROSS_CC)" ]; then $(CROSS_CC) $(PI_FLAGS) -static -o $(PI_OUT)/pi_webcam-aarch64 $(PI_SRC)/*.c; fi
	@echo "pi-webcam: $(PI_OUT)/pi_webcam$(if $(CROSS_CC), and $(PI_OUT)/pi_webcam-aarch64 (static; copy it to the Pi)), sources in $(PI_SRC)"

pi-webcam-test: pi-webcam $(CNN_GOLDEN) ## examples/pi_webcam on synthetic webcam frames, native and aarch64 under QEMU
	@CC="$(CC)" CROSS_CC="$(CROSS_CC)" QEMU="$(QEMU)" tests/c/pi_webcam/run.sh $(PI_SRC) $(CNN_GOLDEN) $(PI_OUT) \
	  && echo "pi-webcam-test: PASS" || { echo "pi-webcam-test: FAIL"; exit 1; }

# The install steps on a fresh Raspberry Pi (tests/c/install.sh): what c-test generated plus
# tests/c/check.c, no GHC, built with Debian's own gcc in an arm64 container per release.
C_DEBIAN ?= trixie bookworm
PODMAN   ?= podman

c-install-test: c-test ## Install steps on a fresh arm64 Debian per C_DEBIAN (podman + QEMU, about 3 min for both)
	@C_DIR="$(C_DIR)" C_MODELS="$(C_MODELS)" C_DEBIAN="$(C_DEBIAN)" PODMAN="$(PODMAN)" tests/c/install.sh

inspect: build $(ONNX) ## Print the decoded graph of ONNX (default: the MNIST CNN)
	$(RUN) inspect $(ONNX)

inspect-all: build $(addprefix $(TM_DIR)/,$(addsuffix .onnx,$(TM_RANDOM))) ## Inspect every test model (tests/models, TM_DIR)
	@for m in $(MODELS_DIR)/*.onnx $(TM_DIR)/*.onnx; do echo "== $$m"; $(RUN) inspect $$m || exit 1; echo; done

clean: ## Remove dist-newstyle and build/
	rm -rf dist-newstyle build

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(abspath $(wildcard .toolchain/v/v)),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := quality provenance uncertainty series
ROOT_SOURCES := $(wildcard *.v)
FMT_TARGETS := $(ROOT_SOURCES) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules

COVERAGE_FILES := estimate.v observation.v observations.v provenance/provenance.v quality/quality.v \
	scalar_fusion_batch.v series/series.v series/sliding_extrema.v series/sliding_median.v \
	uncertainty/cholesky_update.v uncertainty/scalar_fusion.v uncertainty/uncertainty.v

.PHONY: vmod-shim test coverage fmt vet lsan tsan check-ci lint check-imports check-docs ext-probe drift-check drift-gate bridge-provenance check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/observations'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -coverage .build/cover test ./*_test.v $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@set --; for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file") || exit 1; set -- "$$@" --expect "$$path"; \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 75 "$$@"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py --vet-only

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . -name '*_test.v' ! -path './tools/*' ! -path './.build/*' ! -path './.vendor/*' ! -path './.drift*' ! -path './dist/*' | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done


TSAN_TESTS := observations_test.v quality/quality_test.v uncertainty/uncertainty_test.v provenance/provenance_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		out=".build/tsan/$${slug//\//_}"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O1 -g -fno-omit-frame-pointer -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 setarch "$$(uname -m)" -R "$$out"; \
	done

# Verify external VMODULES consumer can import and execute observations and all 4 submodules
# cleanly under both default GC and -gc none without name shadowing.
ext-probe: vmod-shim
	@tmp="$(CURDIR)/.build/ext-probe.$$$$"; \
	mkdir -m 700 "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf "Module { name: 'ext_probe' }\n" > "$$tmp/v.mod"; \
	printf 'module main\nimport time\nimport base.clock\nimport base.errors\nimport kernels.units\nimport observations\nimport observations.quality\nimport observations.provenance\nimport observations.uncertainty\nimport observations.series\nfn probe() ! {\n\tassert observations.version == \x27$(VERSION)\x27\n\tmut mc := clock.new_manual_clock(clock.new_timestamp(1700000000, 0, 0, .utc_z, 0, .manual)!, 1_000_000_000)!\n\tdefer { mc.destroy() }\n\tmut src := provenance.new_source(\x27sensor/temp-1\x27)!\n\tdefer { src.destroy() }\n\tt0 := provenance.from_instant(mc.monotonic_now()!)!\n\tmut obs := observations.new_observation[f64](21.5, src, t0, units.unit_celsius(), quality.valid())!\n\tdefer { obs.destroy() }\n\tmc.advance(50 * time.millisecond)!\n\tt1 := provenance.from_instant(mc.monotonic_now()!)!\n\tval := obs.require_fresh(t1, 100 * time.millisecond)!\n\tassert val == 21.5\n\tmut u := uncertainty.from_std_dev(0.25)!\n\tdefer { u.destroy() }\n\tmut mdl := provenance.new_model(\x27therm\x27, \x271.0\x27, .sample_statistics)!\n\tdefer { mdl.destroy() }\n\tmut est := observations.new_estimate[f64](21.5, src, mdl, t0, units.unit_celsius(), quality.valid(), u)!\n\tdefer { est.destroy() }\n\tassert est.require_fresh(t1, 100 * time.millisecond)! == 21.5\n\tmut win := series.new_window[f64](series.WindowConfig{\n\t\tcapacity:      4\n\t\toverflow:      .reject\n\t\torder:         .non_decreasing\n\t\texpected_unit: units.unit_celsius()\n\t})!\n\tdefer { win.destroy() }\n\twin.push(obs)!\n\tassert win.len() == 1\n\tmut sm := series.new_sliding_median(series.SlidingMedianConfig{ window_size: 3 })!\n\tdefer { sm.destroy() }\n\tsm.push(10.0)!\n\tsm.push(30.0)!\n\tassert sm.median()! == 20.0\n\tmut se := series.new_sliding_extrema(series.SlidingExtremaConfig{ window_size: 3 })!\n\tdefer { se.destroy() }\n\tse.push(10.0)!\n\tse.push(30.0)!\n\tassert se.min()! == 10.0 && se.max()! == 30.0\n\tmut cov := uncertainty.new_isotropic_covariance(2, 4.0)!\n\tdefer { cov.destroy() }\n\tmut chol := uncertainty.cholesky_from_covariance(cov)!\n\tdefer { chol.destroy() }\n\tv := [1.0, 0.5]\n\tdefer { unsafe { v.free() } }\n\tmut chol_up := uncertainty.cholesky_rank1_update(chol, 1.0, v)!\n\tdefer { chol_up.destroy() }\n\tmut chol_dn := uncertainty.cholesky_rank1_downdate(chol_up, 1.0, v)!\n\tdefer { chol_dn.destroy() }\n\tassert chol_dn.dim() == 2\n\tmut batch := [est]\n\tdefer { unsafe { batch.free() } }\n\tmut fused := observations.fuse_scalar_estimates_batch(batch, src, mdl, t1, observations.ReadPolicy{ max_age: 100 * time.millisecond, usability: .valid_only })!\n\tdefer { fused.destroy() }\n\tassert fused.value() or { 0.0 } == 21.5\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	(cd "$$tmp" && VMODULES='$(VMODULES_PATH)' '$(V)' -W run ext_probe.v && VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none run ext_probe.v)

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check: check-imports check-docs ext-probe fmt vet test lsan lint drift-check drift-gate bridge-provenance

check-ci: check tsan

package:
	tools/package.sh observations '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist

// Module provenance provides mandatory source identity, clock-domain-isolated sample
// timestamps (SampleTime), freshness checks, and estimator model provenance (ModelRef).
// Reuses base.clock and base.types; owning types expose clone() and idempotent destroy().
module provenance

import time
import base.clock
import base.errors
import base.types

// Local stable error codes for module observations.provenance (200200..200299).
pub const err_invalid_source = 200201
pub const err_invalid_clock_domain = 200202
pub const err_invalid_timestamp = 200203
pub const err_clock_domain_mismatch = 200204
pub const err_future_sample = 200205
pub const err_invalid_limit = 200206
pub const err_stale_sample = 200207
pub const err_invalid_model = 200208
pub const err_overflow = 200209
pub const err_uninitialized = 200210

// ClockDomain distinguishes non-interchangeable timestamp domains. Zero value .unset fails closed.
// Note: .monotonic_local (domain_id == 0) is strictly process-local; timestamps originating from
// remote hosts or hardware sensors must be constructed with from_device_clock(clock_id, ticks_ns).
pub enum ClockDomain {
	unset
	monotonic_local
	monotonic_manual
	wall_utc
	external_device
}

// SampleTime binds a reading instant to its explicit ClockDomain and domain_id,
// optionally carrying a correlated civil wall Timestamp. Value type; 0 heap allocations.
pub struct SampleTime {
	dom      ClockDomain
	dom_id   u64
	mono_ns  u64
	has_wall bool
	wall_ts  clock.Timestamp
	valid    bool
}

// from_instant builds a SampleTime from a valid base.clock.Instant
// (domain_id == 0 -> .monotonic_local; domain_id > 0 -> .monotonic_manual).
pub fn from_instant(inst clock.Instant) !SampleTime {
	if !inst.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid instant')
	}
	dom := if inst.domain_id() == 0 {
		ClockDomain.monotonic_local
	} else {
		ClockDomain.monotonic_manual
	}
	return SampleTime{
		dom:      dom
		dom_id:   inst.domain_id()
		mono_ns:  inst.nanos()
		has_wall: false
		valid:    true
	}
}

// from_instant_with_wall builds a monotonic SampleTime with an attached correlated civil Timestamp.
pub fn from_instant_with_wall(inst clock.Instant, wall clock.Timestamp) !SampleTime {
	if !inst.is_valid() || !wall.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid instant or wall timestamp')
	}
	dom := if inst.domain_id() == 0 {
		ClockDomain.monotonic_local
	} else {
		ClockDomain.monotonic_manual
	}
	return SampleTime{
		dom:      dom
		dom_id:   inst.domain_id()
		mono_ns:  inst.nanos()
		has_wall: true
		wall_ts:  wall
		valid:    true
	}
}

// from_wall builds a civil .wall_utc SampleTime from a valid base.clock.Timestamp.
pub fn from_wall(wall clock.Timestamp) !SampleTime {
	if !wall.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid wall timestamp')
	}
	return SampleTime{
		dom:      .wall_utc
		dom_id:   0
		has_wall: true
		wall_ts:  wall
		valid:    true
	}
}

// from_device_clock builds an .external_device SampleTime for a non-zero hardware clock_id.
pub fn from_device_clock(clock_id u64, ticks_ns u64) !SampleTime {
	if clock_id == 0 {
		return errors.new_literal(err_invalid_clock_domain, .invalid_input, 'device clock_id must be non-zero')
	}
	return SampleTime{
		dom:      .external_device
		dom_id:   clock_id
		mono_ns:  ticks_ns
		has_wall: false
		valid:    true
	}
}

// from_device_clock_with_wall builds an .external_device SampleTime with correlated civil wall time.
pub fn from_device_clock_with_wall(clock_id u64, ticks_ns u64, wall clock.Timestamp) !SampleTime {
	if clock_id == 0 {
		return errors.new_literal(err_invalid_clock_domain, .invalid_input, 'device clock_id must be non-zero')
	}
	if !wall.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid wall timestamp')
	}
	return SampleTime{
		dom:      .external_device
		dom_id:   clock_id
		mono_ns:  ticks_ns
		has_wall: true
		wall_ts:  wall
		valid:    true
	}
}

// is_valid reports whether st was validly constructed.
pub fn (st SampleTime) is_valid() bool {
	return st.valid && st.dom != .unset
}

// domain returns the ClockDomain of st.
pub fn (st SampleTime) domain() ClockDomain {
	return st.dom
}

// domain_id returns the domain instance identifier (0 for monotonic_local and wall_utc).
pub fn (st SampleTime) domain_id() u64 {
	return st.dom_id
}

// monotonic_ns returns the nanosecond tick counter for monotonic/device domains, or none for wall_utc.
pub fn (st SampleTime) monotonic_ns() ?u64 {
	if !st.is_valid() || st.dom == .wall_utc {
		return none
	}
	return st.mono_ns
}

// wall returns the civil wall Timestamp if present, or none.
pub fn (st SampleTime) wall() ?clock.Timestamp {
	if !st.is_valid() || !st.has_wall {
		return none
	}
	return st.wall_ts
}

// same_domain reports whether st and other are valid and share identical (domain, domain_id).
pub fn (st SampleTime) same_domain(other SampleTime) bool {
	return st.is_valid() && other.is_valid() && st.dom == other.dom && st.dom_id == other.dom_id
}

// age_at returns the elapsed duration now - st within the same clock domain.
// Rejects invalid timestamps, domain mismatch (err_clock_domain_mismatch),
// future sample now < st (err_future_sample), and i64 nanosecond overflow (err_overflow).
pub fn (st SampleTime) age_at(now SampleTime) !time.Duration {
	cmp := st.compare_in_domain(now)!
	if cmp > 0 {
		return errors.new_literal(err_future_sample, .invalid_input, 'sample time is in the future relative to now')
	}
	if cmp == 0 {
		return time.Duration(0)
	}
	if st.dom == .wall_utc {
		mut sec_diff := u64(now.wall_ts.unix_seconds()) - u64(st.wall_ts.unix_seconds())
		mut nsec_diff := now.wall_ts.nanoseconds() - st.wall_ts.nanoseconds()
		if nsec_diff < 0 {
			nsec_diff += 1_000_000_000
			sec_diff -= 1
		}
		if sec_diff > u64(max_i64 / 1_000_000_000) {
			return errors.new_literal(err_overflow, .invalid_input, 'sample age overflows i64 nanoseconds')
		}
		sec_ns := sec_diff * u64(1_000_000_000)
		if u64(nsec_diff) > u64(max_i64) - sec_ns {
			return errors.new_literal(err_overflow, .invalid_input, 'sample age overflows i64 nanoseconds')
		}
		return time.Duration(sec_ns + u64(nsec_diff))
	}
	diff := now.mono_ns - st.mono_ns
	if diff > u64(max_i64) {
		return errors.new_literal(err_overflow, .invalid_input, 'sample age overflows i64 nanoseconds')
	}
	return time.Duration(diff)
}

// is_fresh_at reports whether st is at most max_age old at now within the same clock domain.
// Rejects max_age < 0 with err_invalid_limit.
pub fn (st SampleTime) is_fresh_at(now SampleTime, max_age time.Duration) !bool {
	if !st.is_valid() || !now.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid sample time')
	}
	if !st.same_domain(now) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
	}
	if i64(max_age) < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_age must be non-negative')
	}
	age := st.age_at(now)!
	return i64(age) <= i64(max_age)
}

// require_fresh_at enforces age_at(now) <= max_age and returns the observed age.
// Fails closed with err_stale_sample when age exceeds max_age.
pub fn (st SampleTime) require_fresh_at(now SampleTime, max_age time.Duration) !time.Duration {
	if !st.is_valid() || !now.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid sample time')
	}
	if !st.same_domain(now) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
	}
	if i64(max_age) < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'max_age must be non-negative')
	}
	age := st.age_at(now)!
	if i64(age) > i64(max_age) {
		return errors.new_literal(err_stale_sample, .timeout, 'sample age exceeds max_age')
	}
	return age
}

// compare_in_domain defines a total order on valid SampleTime values within the same clock domain,
// returning -1, 0, or 1 without nanosecond-range overflow (compares u64 ticks or (sec, nsec) pairs).
pub fn (st SampleTime) compare_in_domain(other SampleTime) !int {
	if !st.is_valid() || !other.is_valid() {
		return errors.new_literal(err_invalid_timestamp, .invalid_input, 'invalid sample time')
	}
	if !st.same_domain(other) {
		return errors.new_literal(err_clock_domain_mismatch, .conflict, 'clock domain mismatch')
	}
	if st.dom == .wall_utc {
		s1 := st.wall_ts.unix_seconds()
		s2 := other.wall_ts.unix_seconds()
		if s1 < s2 {
			return -1
		}
		if s1 > s2 {
			return 1
		}
		n1 := st.wall_ts.nanoseconds()
		n2 := other.wall_ts.nanoseconds()
		if n1 < n2 {
			return -1
		}
		if n1 > n2 {
			return 1
		}
		return 0
	}
	if st.mono_ns < other.mono_ns {
		return -1
	}
	if st.mono_ns > other.mono_ns {
		return 1
	}
	return 0
}

// SourceTag is the phantom domain tag for observation source identifiers.
pub struct SourceTag {}

// FrameTag is the phantom domain tag for coordinate/reference frame identifiers.
pub struct FrameTag {}

// ChannelTag is the phantom domain tag for topic/channel/NodeId identifiers.
pub struct ChannelTag {}

// ModelNameTag is the phantom domain tag for estimator model names.
pub struct ModelNameTag {}

// ModelVersionTag is the phantom domain tag for estimator model versions.
pub struct ModelVersionTag {}

// SourceConfig configures construction of a reusable static Source with mandatory id
// and optional frame and channel metadata (per-sample sequence numbers live on Observation[T]).
pub struct SourceConfig {
pub:
	id      string
	frame   string
	channel string
}

// validate verifies SourceConfig fields without mutating or allocating long-lived state.
pub fn (c SourceConfig) validate() ! {
	mut sid := types.id[SourceTag](c.id) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_source, .invalid_input, 'invalid source id')
	}
	sid.destroy()
	if c.frame != '' {
		mut fid := types.id[FrameTag](c.frame) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_source, .invalid_input, 'invalid source frame')
		}
		fid.destroy()
	}
	if c.channel != '' {
		mut chid := types.id[ChannelTag](c.channel) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_source, .invalid_input, 'invalid source channel')
		}
		chid.destroy()
	}
}

// SourceView is a non-owning read-only view of a Source (never call destroy on a view).
pub struct SourceView {
pub:
	id      string
	frame   string
	channel string
}

// Source identifies the static physical or logical origin of an observation stream.
// Single owner of cloned UTF-8 identifiers; call destroy() idempotently under -gc none.
pub struct Source {
mut:
	source_id  types.TypedId[SourceTag]
	frame_id   types.TypedId[FrameTag]
	channel_id types.TypedId[ChannelTag]
}

// new_source constructs a validated Source with mandatory id and no optional metadata.
pub fn new_source(id string) !Source {
	return new_source_with_config(SourceConfig{
		id: id
	})
}

// new_source_with_config constructs a validated Source from cfg, cloning all strings.
pub fn new_source_with_config(cfg SourceConfig) !Source {
	mut sid := types.id[SourceTag](cfg.id) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_source, .invalid_input, 'invalid source id')
	}
	mut ok := false
	mut fid := types.TypedId[FrameTag]{}
	mut chid := types.TypedId[ChannelTag]{}
	defer {
		if !ok {
			sid.destroy()
			fid.destroy()
			chid.destroy()
		}
	}
	if cfg.frame != '' {
		fid = types.id[FrameTag](cfg.frame) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_source, .invalid_input, 'invalid source frame')
		}
	}
	if cfg.channel != '' {
		chid = types.id[ChannelTag](cfg.channel) or {
			errors.destroy_error(err)
			return errors.new_literal(err_invalid_source, .invalid_input, 'invalid source channel')
		}
	}
	ok = true
	return Source{
		source_id:  sid
		frame_id:   fid
		channel_id: chid
	}
}

// is_valid reports whether s holds a constructed non-empty source identifier.
pub fn (s Source) is_valid() bool {
	return s.source_id.is_valid()
}

// id returns a borrowed view of the mandatory source identifier.
pub fn (s Source) id() string {
	return s.source_id.value()
}

// frame returns a borrowed view of the optional reference frame (empty if absent).
pub fn (s Source) frame() string {
	return s.frame_id.value()
}

// channel returns a borrowed view of the optional channel/topic identifier (empty if absent).
pub fn (s Source) channel() string {
	return s.channel_id.value()
}

// equals reports whether s and other are both valid and carry identical source identity.
pub fn (s Source) equals(other Source) bool {
	return s.is_valid() && other.is_valid() && s.id() == other.id()
		&& s.frame() == other.frame() && s.channel() == other.channel()
}

// view returns a zero-allocation borrowed SourceView valid while s lives.
pub fn (s Source) view() SourceView {
	return SourceView{
		id:      s.source_id.value()
		frame:   s.frame_id.value()
		channel: s.channel_id.value()
	}
}

// clone returns an independent owned copy of s (caller must destroy() under -gc none).
pub fn (s Source) clone() Source {
	return Source{
		source_id:  s.source_id.clone()
		frame_id:   s.frame_id.clone()
		channel_id: s.channel_id.clone()
	}
}

// destroy releases owned identifier strings idempotently under -gc none.
pub fn (mut s Source) destroy() {
	s.source_id.destroy()
	s.frame_id.destroy()
	s.channel_id.destroy()
}

// EstimationMethod classifies how an Estimate[T] was produced. Zero value .unset fails closed.
pub enum EstimationMethod {
	unset
	direct_measurement
	sample_statistics
	weighted_fusion
	kalman_filter
	least_squares
	interpolation
	external_model
}

// ModelConfig configures construction of a ModelRef with mandatory name, version, and method.
pub struct ModelConfig {
pub:
	name    string
	version string
	method  EstimationMethod
}

// validate verifies ModelConfig fields without mutating state.
pub fn (c ModelConfig) validate() ! {
	if c.method == .unset {
		return errors.new_literal(err_invalid_model, .invalid_input, 'model estimation method must not be unset')
	}
	mut nm := types.id[ModelNameTag](c.name) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_model, .invalid_input, 'invalid model name')
	}
	nm.destroy()
	mut ver := types.id[ModelVersionTag](c.version) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_model, .invalid_input, 'invalid model version')
	}
	ver.destroy()
}

// ModelView is a non-owning read-only view of a ModelRef (never call destroy on a view).
pub struct ModelView {
pub:
	name    string
	version string
	method  EstimationMethod
}

// ModelRef records mandatory model provenance for an Estimate[T].
// Single owner of cloned UTF-8 strings; call destroy() idempotently under -gc none.
pub struct ModelRef {
mut:
	model_name types.TypedId[ModelNameTag]
	model_ver  types.TypedId[ModelVersionTag]
	meth       EstimationMethod
}

// new_model constructs a validated ModelRef from name, version, and EstimationMethod.
pub fn new_model(name string, version string, method EstimationMethod) !ModelRef {
	return new_model_with_config(ModelConfig{
		name:    name
		version: version
		method:  method
	})
}

// new_model_with_config constructs a validated ModelRef from cfg, cloning strings.
pub fn new_model_with_config(cfg ModelConfig) !ModelRef {
	if cfg.method == .unset {
		return errors.new_literal(err_invalid_model, .invalid_input, 'model estimation method must not be unset')
	}
	mut nm := types.id[ModelNameTag](cfg.name) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_model, .invalid_input, 'invalid model name')
	}
	mut ok := false
	mut ver := types.TypedId[ModelVersionTag]{}
	defer {
		if !ok {
			nm.destroy()
			ver.destroy()
		}
	}
	ver = types.id[ModelVersionTag](cfg.version) or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_model, .invalid_input, 'invalid model version')
	}
	ok = true
	return ModelRef{
		model_name: nm
		model_ver:  ver
		meth:       cfg.method
	}
}

// is_valid reports whether m holds a constructed ModelRef.
pub fn (m ModelRef) is_valid() bool {
	return m.model_name.is_valid() && m.model_ver.is_valid() && m.meth != .unset
}

// name returns a borrowed view of the model name.
pub fn (m ModelRef) name() string {
	return m.model_name.value()
}

// version returns a borrowed view of the model version string.
pub fn (m ModelRef) version() string {
	return m.model_ver.value()
}

// method returns the EstimationMethod of m.
pub fn (m ModelRef) method() EstimationMethod {
	return m.meth
}

// equals reports whether m and other are both valid and identical.
pub fn (m ModelRef) equals(other ModelRef) bool {
	return m.is_valid() && other.is_valid() && m.name() == other.name()
		&& m.version() == other.version() && m.meth == other.meth
}

// view returns a zero-allocation borrowed ModelView valid while m lives.
pub fn (m ModelRef) view() ModelView {
	return ModelView{
		name:    m.model_name.value()
		version: m.model_ver.value()
		method:  m.meth
	}
}

// clone returns an independent owned copy of m (caller must destroy() under -gc none).
pub fn (m ModelRef) clone() ModelRef {
	return ModelRef{
		model_name: m.model_name.clone()
		model_ver:  m.model_ver.clone()
		meth:       m.meth
	}
}

// destroy releases owned identifier strings idempotently under -gc none.
pub fn (mut m ModelRef) destroy() {
	m.model_name.destroy()
	m.model_ver.destroy()
	m.meth = .unset
}

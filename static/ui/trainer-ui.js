//#region node_modules/@vue/shared/dist/shared.esm-bundler.js
// @__NO_SIDE_EFFECTS__
function e(e) {
	let t = /* @__PURE__ */ Object.create(null);
	for (let n of e.split(",")) t[n] = 1;
	return (e) => e in t;
}
var t = {}, n = [], r = () => {}, i = () => !1, a = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && (e.charCodeAt(2) > 122 || e.charCodeAt(2) < 97), o = (e) => e.startsWith("onUpdate:"), s = Object.assign, c = (e, t) => {
	let n = e.indexOf(t);
	n > -1 && e.splice(n, 1);
}, l = Object.prototype.hasOwnProperty, u = (e, t) => l.call(e, t), d = Array.isArray, f = (e) => x(e) === "[object Map]", p = (e) => x(e) === "[object Set]", m = (e) => x(e) === "[object Date]", h = (e) => typeof e == "function", g = (e) => typeof e == "string", _ = (e) => typeof e == "symbol", v = (e) => typeof e == "object" && !!e, y = (e) => (v(e) || h(e)) && h(e.then) && h(e.catch), b = Object.prototype.toString, x = (e) => b.call(e), S = (e) => x(e).slice(8, -1), C = (e) => x(e) === "[object Object]", w = (e) => g(e) && e !== "NaN" && e[0] !== "-" && "" + parseInt(e, 10) === e, ee = /* @__PURE__ */ e(",key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted"), te = (e) => {
	let t = /* @__PURE__ */ Object.create(null);
	return ((n) => t[n] || (t[n] = e(n)));
}, T = /-\w/g, E = te((e) => e.replace(T, (e) => e.slice(1).toUpperCase())), ne = /\B([A-Z])/g, D = te((e) => e.replace(ne, "-$1").toLowerCase()), re = te((e) => e.charAt(0).toUpperCase() + e.slice(1)), ie = te((e) => e ? `on${re(e)}` : ""), ae = (e, t) => !Object.is(e, t), oe = (e, ...t) => {
	for (let n = 0; n < e.length; n++) e[n](...t);
}, O = (e, t, n, r = !1) => {
	Object.defineProperty(e, t, {
		configurable: !0,
		enumerable: !1,
		writable: r,
		value: n
	});
}, se = (e) => {
	let t = parseFloat(e);
	return isNaN(t) ? e : t;
}, ce = (e) => {
	let t = g(e) ? Number(e) : NaN;
	return isNaN(t) ? e : t;
}, le, ue = () => le ||= typeof globalThis < "u" ? globalThis : typeof self < "u" ? self : typeof window < "u" ? window : typeof global < "u" ? global : {};
function de(e) {
	if (d(e)) {
		let t = {};
		for (let n = 0; n < e.length; n++) {
			let r = e[n], i = g(r) ? he(r) : de(r);
			if (i) for (let e in i) t[e] = i[e];
		}
		return t;
	}
	if (g(e) || v(e)) return e;
}
var fe = /;(?![^(]*\))/g, pe = /:([^]+)/, me = /\/\*[^]*?\*\//g;
function he(e) {
	let t = {};
	return e.replace(me, "").split(fe).forEach((e) => {
		if (e) {
			let n = e.split(pe);
			n.length > 1 && (t[n[0].trim()] = n[1].trim());
		}
	}), t;
}
function k(e) {
	let t = "";
	if (g(e)) t = e;
	else if (d(e)) for (let n = 0; n < e.length; n++) {
		let r = k(e[n]);
		r && (t += r + " ");
	}
	else if (v(e)) for (let n in e) e[n] && (t += n + " ");
	return t.trim();
}
var ge = "itemscope,allowfullscreen,formnovalidate,ismap,nomodule,novalidate,readonly", _e = /* @__PURE__ */ e(ge);
ge + "";
function ve(e) {
	return !!e || e === "";
}
function ye(e, t) {
	if (e.length !== t.length) return !1;
	let n = !0;
	for (let r = 0; n && r < e.length; r++) n = be(e[r], t[r]);
	return n;
}
function be(e, t) {
	if (e === t) return !0;
	let n = m(e), r = m(t);
	if (n || r) return n && r ? e.getTime() === t.getTime() : !1;
	if (n = _(e), r = _(t), n || r) return e === t;
	if (n = d(e), r = d(t), n || r) return n && r ? ye(e, t) : !1;
	if (n = v(e), r = v(t), n || r) {
		if (!n || !r || Object.keys(e).length !== Object.keys(t).length) return !1;
		for (let n in e) {
			let r = e.hasOwnProperty(n), i = t.hasOwnProperty(n);
			if (r && !i || !r && i || !be(e[n], t[n])) return !1;
		}
	}
	return String(e) === String(t);
}
function xe(e, t) {
	return e.findIndex((e) => be(e, t));
}
var Se = (e) => !!(e && e.__v_isRef === !0), A = (e) => g(e) ? e : e == null ? "" : d(e) || v(e) && (e.toString === b || !h(e.toString)) ? Se(e) ? A(e.value) : JSON.stringify(e, Ce, 2) : String(e), Ce = (e, t) => Se(t) ? Ce(e, t.value) : f(t) ? { [`Map(${t.size})`]: [...t.entries()].reduce((e, [t, n], r) => (e[we(t, r) + " =>"] = n, e), {}) } : p(t) ? { [`Set(${t.size})`]: [...t.values()].map((e) => we(e)) } : _(t) ? we(t) : v(t) && !d(t) && !C(t) ? String(t) : t, we = (e, t = "") => _(e) ? `Symbol(${e.description ?? t})` : e, j, Te = class {
	constructor(e = !1) {
		this.detached = e, this._active = !0, this._on = 0, this.effects = [], this.cleanups = [], this._isPaused = !1, this._warnOnRun = !0, this.__v_skip = !0, !e && j && (j.active ? (this.parent = j, this.index = (j.scopes || (j.scopes = [])).push(this) - 1) : (this._active = !1, this._warnOnRun = !1));
	}
	get active() {
		return this._active;
	}
	pause() {
		if (this._active) {
			this._isPaused = !0;
			let e, t;
			if (this.scopes) {
				let n = this.scopes.slice();
				for (e = 0, t = n.length; e < t; e++) n[e].pause();
			}
			for (e = 0, t = this.effects.length; e < t; e++) this.effects[e].pause();
		}
	}
	resume() {
		if (this._active && this._isPaused) {
			this._isPaused = !1;
			let e, t;
			if (this.scopes) {
				let n = this.scopes.slice();
				for (e = 0, t = n.length; e < t; e++) n[e].resume();
			}
			let n = this.effects.slice();
			for (e = 0, t = n.length; e < t; e++) n[e].resume();
		}
	}
	run(e) {
		if (this._active) {
			let t = j;
			try {
				return j = this, e();
			} finally {
				j = t;
			}
		}
	}
	on() {
		++this._on === 1 && (this.prevScope = j, j = this);
	}
	off() {
		if (this._on > 0 && --this._on === 0) {
			if (j === this) j = this.prevScope;
			else {
				let e = j;
				for (; e;) {
					if (e.prevScope === this) {
						e.prevScope = this.prevScope;
						break;
					}
					e = e.prevScope;
				}
			}
			this.prevScope = void 0;
		}
	}
	stop(e) {
		if (this._active) {
			this._active = !1;
			let t, n;
			for (t = 0, n = this.effects.length; t < n; t++) this.effects[t].stop();
			for (this.effects.length = 0, t = 0, n = this.cleanups.length; t < n; t++) this.cleanups[t]();
			if (this.cleanups.length = 0, this.scopes) {
				let e = this.scopes.slice();
				for (t = 0, n = e.length; t < n; t++) e[t].stop(!0);
				this.scopes.length = 0;
			}
			if (!this.detached && this.parent && !e) {
				let e = this.parent.scopes.pop();
				e && e !== this && (this.parent.scopes[this.index] = e, e.index = this.index);
			}
			this.parent = void 0;
		}
	}
};
function Ee() {
	return j;
}
var M, De = /* @__PURE__ */ new WeakSet(), Oe = class {
	constructor(e) {
		this.fn = e, this.deps = void 0, this.depsTail = void 0, this.flags = 5, this.next = void 0, this.cleanup = void 0, this.scheduler = void 0, j && (j.active ? j.effects.push(this) : this.flags &= -2);
	}
	pause() {
		this.flags |= 64;
	}
	resume() {
		this.flags & 64 && (this.flags &= -65, De.has(this) && (De.delete(this), this.trigger()));
	}
	notify() {
		this.flags & 2 && !(this.flags & 32) || this.flags & 8 || Me(this);
	}
	run() {
		if (!(this.flags & 1)) return this.fn();
		this.flags |= 2, Ge(this), Fe(this);
		let e = M, t = Ve;
		M = this, Ve = !0;
		try {
			return this.fn();
		} finally {
			Ie(this), M = e, Ve = t, this.flags &= -3;
		}
	}
	stop() {
		if (this.flags & 1) {
			for (let e = this.deps; e; e = e.nextDep) ze(e);
			this.deps = this.depsTail = void 0, Ge(this), this.onStop && this.onStop(), this.flags &= -2;
		}
	}
	trigger() {
		this.flags & 64 ? De.add(this) : this.scheduler ? this.scheduler() : this.runIfDirty();
	}
	runIfDirty() {
		Le(this) && this.run();
	}
	get dirty() {
		return Le(this);
	}
}, ke = 0, Ae, je;
function Me(e, t = !1) {
	if (e.flags |= 8, t) {
		e.next = je, je = e;
		return;
	}
	e.next = Ae, Ae = e;
}
function Ne() {
	ke++;
}
function Pe() {
	if (--ke > 0) return;
	if (je) {
		let e = je;
		for (je = void 0; e;) {
			let t = e.next;
			e.next = void 0, e.flags &= -9, e = t;
		}
	}
	let e;
	for (; Ae;) {
		let t = Ae;
		for (Ae = void 0; t;) {
			let n = t.next;
			if (t.next = void 0, t.flags &= -9, t.flags & 1) try {
				t.trigger();
			} catch (t) {
				e ||= t;
			}
			t = n;
		}
	}
	if (e) throw e;
}
function Fe(e) {
	for (let t = e.deps; t; t = t.nextDep) t.version = -1, t.prevActiveLink = t.dep.activeLink, t.dep.activeLink = t;
}
function Ie(e) {
	let t, n = e.depsTail, r = n;
	for (; r;) {
		let e = r.prevDep;
		r.version === -1 ? (r === n && (n = e), ze(r), Be(r)) : t = r, r.dep.activeLink = r.prevActiveLink, r.prevActiveLink = void 0, r = e;
	}
	e.deps = t, e.depsTail = n;
}
function Le(e) {
	for (let t = e.deps; t; t = t.nextDep) if (t.dep.version !== t.version || t.dep.computed && (Re(t.dep.computed) || t.dep.version !== t.version)) return !0;
	return !!e._dirty;
}
function Re(e) {
	if (e.flags & 4 && !(e.flags & 16) || (e.flags &= -17, e.globalVersion === Ke) || (e.globalVersion = Ke, !e.isSSR && e.flags & 128 && (!e.deps && !e._dirty || !Le(e)))) return;
	e.flags |= 2;
	let t = e.dep, n = M, r = Ve;
	M = e, Ve = !0;
	try {
		Fe(e);
		let n = e.fn(e._value);
		(t.version === 0 || ae(n, e._value)) && (e.flags |= 128, e._value = n, t.version++);
	} catch (e) {
		throw t.version++, e;
	} finally {
		M = n, Ve = r, Ie(e), e.flags &= -3;
	}
}
function ze(e, t = !1) {
	let { dep: n, prevSub: r, nextSub: i } = e;
	if (r && (r.nextSub = i, e.prevSub = void 0), i && (i.prevSub = r, e.nextSub = void 0), n.subs === e && (n.subs = r, !r && n.computed)) {
		n.computed.flags &= -5;
		for (let e = n.computed.deps; e; e = e.nextDep) ze(e, !0);
	}
	!t && !--n.sc && n.map && n.map.delete(n.key);
}
function Be(e) {
	let { prevDep: t, nextDep: n } = e;
	t && (t.nextDep = n, e.prevDep = void 0), n && (n.prevDep = t, e.nextDep = void 0);
}
var Ve = !0, He = [];
function Ue() {
	He.push(Ve), Ve = !1;
}
function We() {
	let e = He.pop();
	Ve = e === void 0 || e;
}
function Ge(e) {
	let { cleanup: t } = e;
	if (e.cleanup = void 0, t) {
		let e = M;
		M = void 0;
		try {
			t();
		} finally {
			M = e;
		}
	}
}
var Ke = 0, qe = class {
	constructor(e, t) {
		this.sub = e, this.dep = t, this.version = t.version, this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0;
	}
}, Je = class {
	constructor(e) {
		this.computed = e, this.version = 0, this.activeLink = void 0, this.subs = void 0, this.map = void 0, this.key = void 0, this.sc = 0, this.__v_skip = !0;
	}
	track(e) {
		if (!M || !Ve || M === this.computed) return;
		let t = this.activeLink;
		if (t === void 0 || t.sub !== M) t = this.activeLink = new qe(M, this), M.deps ? (t.prevDep = M.depsTail, M.depsTail.nextDep = t, M.depsTail = t) : M.deps = M.depsTail = t, Ye(t);
		else if (t.version === -1 && (t.version = this.version, t.nextDep)) {
			let e = t.nextDep;
			e.prevDep = t.prevDep, t.prevDep && (t.prevDep.nextDep = e), t.prevDep = M.depsTail, t.nextDep = void 0, M.depsTail.nextDep = t, M.depsTail = t, M.deps === t && (M.deps = e);
		}
		return t;
	}
	trigger(e) {
		this.version++, Ke++, this.notify(e);
	}
	notify(e) {
		Ne();
		try {
			for (let e = this.subs; e; e = e.prevSub) e.sub.notify() && e.sub.dep.notify();
		} finally {
			Pe();
		}
	}
};
function Ye(e) {
	if (e.dep.sc++, e.sub.flags & 4) {
		let t = e.dep.computed;
		if (t && !e.dep.subs) {
			t.flags |= 20;
			for (let e = t.deps; e; e = e.nextDep) Ye(e);
		}
		let n = e.dep.subs;
		n !== e && (e.prevSub = n, n && (n.nextSub = e)), e.dep.subs = e;
	}
}
var Xe = /* @__PURE__ */ new WeakMap(), Ze = /* @__PURE__ */ Symbol(""), Qe = /* @__PURE__ */ Symbol(""), $e = /* @__PURE__ */ Symbol("");
function et(e, t, n) {
	if (Ve && M) {
		let t = Xe.get(e);
		t || Xe.set(e, t = /* @__PURE__ */ new Map());
		let r = t.get(n);
		r || (t.set(n, r = new Je()), r.map = t, r.key = n), r.track();
	}
}
function tt(e, t, n, r, i, a) {
	let o = Xe.get(e);
	if (!o) {
		Ke++;
		return;
	}
	let s = (e) => {
		e && e.trigger();
	};
	if (Ne(), t === "clear") o.forEach(s);
	else {
		let i = d(e), a = i && w(n);
		if (i && n === "length") {
			let e = Number(r);
			o.forEach((t, n) => {
				(n === "length" || n === $e || !_(n) && n >= e) && s(t);
			});
		} else switch ((n !== void 0 || o.has(void 0)) && s(o.get(n)), a && s(o.get($e)), t) {
			case "add":
				i ? a && s(o.get("length")) : (s(o.get(Ze)), f(e) && s(o.get(Qe)));
				break;
			case "delete":
				i || (s(o.get(Ze)), f(e) && s(o.get(Qe)));
				break;
			case "set": f(e) && s(o.get(Ze));
		}
	}
	Pe();
}
function nt(e) {
	let t = /* @__PURE__ */ N(e);
	return t === e ? t : (et(t, "iterate", $e), /* @__PURE__ */ Vt(e) ? t : t.map(Wt));
}
function rt(e) {
	return et(e = /* @__PURE__ */ N(e), "iterate", $e), e;
}
function it(e, t) {
	return /* @__PURE__ */ Bt(e) ? Gt(/* @__PURE__ */ zt(e) ? Wt(t) : t) : Wt(t);
}
var at = {
	__proto__: null,
	[Symbol.iterator]() {
		return ot(this, Symbol.iterator, (e) => it(this, e));
	},
	concat(...e) {
		return nt(this).concat(...e.map((e) => d(e) ? nt(e) : e));
	},
	entries() {
		return ot(this, "entries", (e) => (e[1] = it(this, e[1]), e));
	},
	every(e, t) {
		return ct(this, "every", e, t, void 0, arguments);
	},
	filter(e, t) {
		return ct(this, "filter", e, t, (e) => e.map((e) => it(this, e)), arguments);
	},
	find(e, t) {
		return ct(this, "find", e, t, (e) => it(this, e), arguments);
	},
	findIndex(e, t) {
		return ct(this, "findIndex", e, t, void 0, arguments);
	},
	findLast(e, t) {
		return ct(this, "findLast", e, t, (e) => it(this, e), arguments);
	},
	findLastIndex(e, t) {
		return ct(this, "findLastIndex", e, t, void 0, arguments);
	},
	forEach(e, t) {
		return ct(this, "forEach", e, t, void 0, arguments);
	},
	includes(...e) {
		return ut(this, "includes", e);
	},
	indexOf(...e) {
		return ut(this, "indexOf", e);
	},
	join(e) {
		return nt(this).join(e);
	},
	lastIndexOf(...e) {
		return ut(this, "lastIndexOf", e);
	},
	map(e, t) {
		return ct(this, "map", e, t, void 0, arguments);
	},
	pop() {
		return dt(this, "pop");
	},
	push(...e) {
		return dt(this, "push", e);
	},
	reduce(e, ...t) {
		return lt(this, "reduce", e, t);
	},
	reduceRight(e, ...t) {
		return lt(this, "reduceRight", e, t);
	},
	shift() {
		return dt(this, "shift");
	},
	some(e, t) {
		return ct(this, "some", e, t, void 0, arguments);
	},
	splice(...e) {
		return dt(this, "splice", e);
	},
	toReversed() {
		return nt(this).toReversed();
	},
	toSorted(e) {
		return nt(this).toSorted(e);
	},
	toSpliced(...e) {
		return nt(this).toSpliced(...e);
	},
	unshift(...e) {
		return dt(this, "unshift", e);
	},
	values() {
		return ot(this, "values", (e) => it(this, e));
	}
};
function ot(e, t, n) {
	let r = rt(e), i = r[t]();
	return r !== e && !/* @__PURE__ */ Vt(e) && (i._next = i.next, i.next = () => {
		let e = i._next();
		return e.done || (e.value = n(e.value)), e;
	}), i;
}
var st = Array.prototype;
function ct(e, t, n, r, i, a) {
	let o = rt(e), s = o !== e && !/* @__PURE__ */ Vt(e), c = o[t];
	if (c !== st[t]) {
		let t = c.apply(e, a);
		return s ? Wt(t) : t;
	}
	let l = n;
	o !== e && (s ? l = function(t, r) {
		return n.call(this, it(e, t), r, e);
	} : n.length > 2 && (l = function(t, r) {
		return n.call(this, t, r, e);
	}));
	let u = c.call(o, l, r);
	return s && i ? i(u) : u;
}
function lt(e, t, n, r) {
	let i = rt(e), a = i !== e && !/* @__PURE__ */ Vt(e), o = n, s = !1;
	i !== e && (a ? (s = r.length === 0, o = function(t, r, i) {
		return s && (s = !1, t = it(e, t)), n.call(this, t, it(e, r), i, e);
	}) : n.length > 3 && (o = function(t, r, i) {
		return n.call(this, t, r, i, e);
	}));
	let c = i[t](o, ...r);
	return s ? it(e, c) : c;
}
function ut(e, t, n) {
	let r = /* @__PURE__ */ N(e);
	et(r, "iterate", $e);
	let i = r[t](...n);
	return (i === -1 || i === !1) && /* @__PURE__ */ Ht(n[0]) ? (n[0] = /* @__PURE__ */ N(n[0]), r[t](...n)) : i;
}
function dt(e, t, n = []) {
	Ue(), Ne();
	let r = (/* @__PURE__ */ N(e))[t].apply(e, n);
	return Pe(), We(), r;
}
var ft = /* @__PURE__ */ e("__proto__,__v_isRef,__isVue"), pt = new Set(/* @__PURE__ */ Object.getOwnPropertyNames(Symbol).filter((e) => e !== "arguments" && e !== "caller").map((e) => Symbol[e]).filter(_));
function mt(e) {
	_(e) || (e = String(e));
	let t = /* @__PURE__ */ N(this);
	return et(t, "has", e), t.hasOwnProperty(e);
}
var ht = class {
	constructor(e = !1, t = !1) {
		this._isReadonly = e, this._isShallow = t;
	}
	get(e, t, n) {
		if (t === "__v_skip") return e.__v_skip;
		let r = this._isReadonly, i = this._isShallow;
		if (t === "__v_isReactive") return !r;
		if (t === "__v_isReadonly") return r;
		if (t === "__v_isShallow") return i;
		if (t === "__v_raw") return n === (r ? i ? Nt : Mt : i ? jt : At).get(e) || Object.getPrototypeOf(e) === Object.getPrototypeOf(n) ? e : void 0;
		let a = d(e);
		if (!r) {
			let e;
			if (a && (e = at[t])) return e;
			if (t === "hasOwnProperty") return mt;
		}
		let o = Reflect.get(e, t, /* @__PURE__ */ Kt(e) ? e : n);
		if ((_(t) ? pt.has(t) : ft(t)) || (r || et(e, "get", t), i)) return o;
		if (/* @__PURE__ */ Kt(o)) {
			let e = a && w(t) ? o : o.value;
			return r && v(e) ? /* @__PURE__ */ Lt(e) : e;
		}
		return v(o) ? r ? /* @__PURE__ */ Lt(o) : /* @__PURE__ */ Ft(o) : o;
	}
}, gt = class extends ht {
	constructor(e = !1) {
		super(!1, e);
	}
	set(e, t, n, r) {
		let i = e[t], a = d(e) && w(t);
		if (!this._isShallow) {
			let e = /* @__PURE__ */ Bt(i);
			if (!/* @__PURE__ */ Vt(n) && !/* @__PURE__ */ Bt(n) && (i = /* @__PURE__ */ N(i), n = /* @__PURE__ */ N(n)), !a && /* @__PURE__ */ Kt(i) && !/* @__PURE__ */ Kt(n)) return e || (i.value = n), !0;
		}
		let o = a ? Number(t) < e.length : u(e, t), s = Reflect.set(e, t, n, /* @__PURE__ */ Kt(e) ? e : r);
		return e === /* @__PURE__ */ N(r) && s && (o ? ae(n, i) && tt(e, "set", t, n, i) : tt(e, "add", t, n)), s;
	}
	deleteProperty(e, t) {
		let n = u(e, t), r = e[t], i = Reflect.deleteProperty(e, t);
		return i && n && tt(e, "delete", t, void 0, r), i;
	}
	has(e, t) {
		let n = Reflect.has(e, t);
		return (!_(t) || !pt.has(t)) && et(e, "has", t), n;
	}
	ownKeys(e) {
		return et(e, "iterate", d(e) ? "length" : Ze), Reflect.ownKeys(e);
	}
}, _t = class extends ht {
	constructor(e = !1) {
		super(!0, e);
	}
	set(e, t) {
		return !0;
	}
	deleteProperty(e, t) {
		return !0;
	}
}, vt = /* @__PURE__ */ new gt(), yt = /* @__PURE__ */ new _t(), bt = /* @__PURE__ */ new gt(!0), xt = (e) => e, St = (e) => Reflect.getPrototypeOf(e);
function Ct(e, t, n) {
	return function(...r) {
		let i = this.__v_raw, a = /* @__PURE__ */ N(i), o = f(a), c = e === "entries" || e === Symbol.iterator && o, l = e === "keys" && o, u = i[e](...r), d = n ? xt : t ? Gt : Wt;
		return !t && et(a, "iterate", l ? Qe : Ze), s(Object.create(u), { next() {
			let { value: e, done: t } = u.next();
			return t ? {
				value: e,
				done: t
			} : {
				value: c ? [d(e[0]), d(e[1])] : d(e),
				done: t
			};
		} });
	};
}
function wt(e) {
	return function(...t) {
		return e === "delete" ? !1 : e === "clear" ? void 0 : this;
	};
}
function Tt(e, t) {
	let n = {
		get(n) {
			let r = this.__v_raw, i = /* @__PURE__ */ N(r), a = /* @__PURE__ */ N(n);
			e || (ae(n, a) && et(i, "get", n), et(i, "get", a));
			let { has: o } = St(i), s = t ? xt : e ? Gt : Wt;
			if (o.call(i, n)) return s(r.get(n));
			if (o.call(i, a)) return s(r.get(a));
			r !== i && r.get(n);
		},
		get size() {
			let t = this.__v_raw;
			return !e && et(/* @__PURE__ */ N(t), "iterate", Ze), t.size;
		},
		has(t) {
			let n = this.__v_raw, r = /* @__PURE__ */ N(n), i = /* @__PURE__ */ N(t);
			return e || (ae(t, i) && et(r, "has", t), et(r, "has", i)), t === i ? n.has(t) : n.has(t) || n.has(i);
		},
		forEach(n, r) {
			let i = this, a = i.__v_raw, o = /* @__PURE__ */ N(a), s = t ? xt : e ? Gt : Wt;
			return !e && et(o, "iterate", Ze), a.forEach((e, t) => n.call(r, s(e), s(t), i));
		}
	};
	return s(n, e ? {
		add: wt("add"),
		set: wt("set"),
		delete: wt("delete"),
		clear: wt("clear")
	} : {
		add(e) {
			let n = /* @__PURE__ */ N(this), r = St(n), i = /* @__PURE__ */ N(e), a = !t && !/* @__PURE__ */ Vt(e) && !/* @__PURE__ */ Bt(e) ? i : e;
			return r.has.call(n, a) || ae(e, a) && r.has.call(n, e) || ae(i, a) && r.has.call(n, i) || (n.add(a), tt(n, "add", a, a)), this;
		},
		set(e, n) {
			!t && !/* @__PURE__ */ Vt(n) && !/* @__PURE__ */ Bt(n) && (n = /* @__PURE__ */ N(n));
			let r = /* @__PURE__ */ N(this), { has: i, get: a } = St(r), o = i.call(r, e);
			o ||= (e = /* @__PURE__ */ N(e), i.call(r, e));
			let s = a.call(r, e);
			return r.set(e, n), o ? ae(n, s) && tt(r, "set", e, n, s) : tt(r, "add", e, n), this;
		},
		delete(e) {
			let t = /* @__PURE__ */ N(this), { has: n, get: r } = St(t), i = n.call(t, e);
			i ||= (e = /* @__PURE__ */ N(e), n.call(t, e));
			let a = r ? r.call(t, e) : void 0, o = t.delete(e);
			return i && tt(t, "delete", e, void 0, a), o;
		},
		clear() {
			let e = /* @__PURE__ */ N(this), t = e.size !== 0, n = e.clear();
			return t && tt(e, "clear", void 0, void 0, void 0), n;
		}
	}), [
		"keys",
		"values",
		"entries",
		Symbol.iterator
	].forEach((r) => {
		n[r] = Ct(r, e, t);
	}), n;
}
function Et(e, t) {
	let n = Tt(e, t);
	return (t, r, i) => r === "__v_isReactive" ? !e : r === "__v_isReadonly" ? e : r === "__v_raw" ? t : Reflect.get(u(n, r) && r in t ? n : t, r, i);
}
var Dt = { get: /* @__PURE__ */ Et(!1, !1) }, Ot = { get: /* @__PURE__ */ Et(!1, !0) }, kt = { get: /* @__PURE__ */ Et(!0, !1) }, At = /* @__PURE__ */ new WeakMap(), jt = /* @__PURE__ */ new WeakMap(), Mt = /* @__PURE__ */ new WeakMap(), Nt = /* @__PURE__ */ new WeakMap();
function Pt(e) {
	switch (e) {
		case "Object":
		case "Array": return 1;
		case "Map":
		case "Set":
		case "WeakMap":
		case "WeakSet": return 2;
		default: return 0;
	}
}
// @__NO_SIDE_EFFECTS__
function Ft(e) {
	return /* @__PURE__ */ Bt(e) ? e : Rt(e, !1, vt, Dt, At);
}
// @__NO_SIDE_EFFECTS__
function It(e) {
	return Rt(e, !1, bt, Ot, jt);
}
// @__NO_SIDE_EFFECTS__
function Lt(e) {
	return Rt(e, !0, yt, kt, Mt);
}
function Rt(e, t, n, r, i) {
	if (!v(e) || e.__v_raw && !(t && e.__v_isReactive) || e.__v_skip || !Object.isExtensible(e)) return e;
	let a = i.get(e);
	if (a) return a;
	let o = Pt(S(e));
	if (o === 0) return e;
	let s = new Proxy(e, o === 2 ? r : n);
	return i.set(e, s), s;
}
// @__NO_SIDE_EFFECTS__
function zt(e) {
	return /* @__PURE__ */ Bt(e) ? /* @__PURE__ */ zt(e.__v_raw) : !!(e && e.__v_isReactive);
}
// @__NO_SIDE_EFFECTS__
function Bt(e) {
	return !!(e && e.__v_isReadonly);
}
// @__NO_SIDE_EFFECTS__
function Vt(e) {
	return !!(e && e.__v_isShallow);
}
// @__NO_SIDE_EFFECTS__
function Ht(e) {
	return e ? !!e.__v_raw : !1;
}
// @__NO_SIDE_EFFECTS__
function N(e) {
	let t = e && e.__v_raw;
	return t ? /* @__PURE__ */ N(t) : e;
}
function Ut(e) {
	return !u(e, "__v_skip") && Object.isExtensible(e) && O(e, "__v_skip", !0), e;
}
var Wt = (e) => v(e) ? /* @__PURE__ */ Ft(e) : e, Gt = (e) => v(e) ? /* @__PURE__ */ Lt(e) : e;
// @__NO_SIDE_EFFECTS__
function Kt(e) {
	return e ? e.__v_isRef === !0 : !1;
}
// @__NO_SIDE_EFFECTS__
function P(e) {
	return qt(e, !1);
}
function qt(e, t) {
	return /* @__PURE__ */ Kt(e) ? e : new Jt(e, t);
}
var Jt = class {
	constructor(e, t) {
		this.dep = new Je(), this.__v_isRef = !0, this.__v_isShallow = !1, this._rawValue = t ? e : /* @__PURE__ */ N(e), this._value = t ? e : Wt(e), this.__v_isShallow = t;
	}
	get value() {
		return this.dep.track(), this._value;
	}
	set value(e) {
		let t = this._rawValue, n = this.__v_isShallow || /* @__PURE__ */ Vt(e) || /* @__PURE__ */ Bt(e);
		e = n ? e : /* @__PURE__ */ N(e), ae(e, t) && (this._rawValue = e, this._value = n ? e : Wt(e), this.dep.trigger());
	}
};
function F(e) {
	return /* @__PURE__ */ Kt(e) ? e.value : e;
}
var Yt = {
	get: (e, t, n) => t === "__v_raw" ? e : F(Reflect.get(e, t, n)),
	set: (e, t, n, r) => {
		let i = e[t];
		return /* @__PURE__ */ Kt(i) && !/* @__PURE__ */ Kt(n) ? (i.value = n, !0) : Reflect.set(e, t, n, r);
	}
};
function Xt(e) {
	return /* @__PURE__ */ zt(e) ? e : new Proxy(e, Yt);
}
var Zt = class {
	constructor(e, t, n) {
		this.fn = e, this.setter = t, this._value = void 0, this.dep = new Je(this), this.__v_isRef = !0, this.deps = void 0, this.depsTail = void 0, this.flags = 16, this.globalVersion = Ke - 1, this.next = void 0, this.effect = this, this.__v_isReadonly = !t, this.isSSR = n;
	}
	notify() {
		if (this.flags |= 16, !(this.flags & 8) && M !== this) return Me(this, !0), !0;
	}
	get value() {
		let e = this.dep.track();
		return Re(this), e && (e.version = this.dep.version), this._value;
	}
	set value(e) {
		this.setter && this.setter(e);
	}
};
// @__NO_SIDE_EFFECTS__
function Qt(e, t, n = !1) {
	let r, i;
	return h(e) ? r = e : (r = e.get, i = e.set), new Zt(r, i, n);
}
var $t = {}, en = /* @__PURE__ */ new WeakMap(), tn = void 0;
function nn(e, t = !1, n = tn) {
	if (n) {
		let t = en.get(n);
		t || en.set(n, t = []), t.push(e);
	}
}
function rn(e, n, i = t) {
	let { immediate: a, deep: o, once: s, scheduler: l, augmentJob: u, call: f } = i, p = (e) => o ? e : /* @__PURE__ */ Vt(e) || o === !1 || o === 0 ? an(e, 1) : an(e), m, g, _, v, y = !1, b = !1;
	if (/* @__PURE__ */ Kt(e) ? (g = () => e.value, y = /* @__PURE__ */ Vt(e)) : /* @__PURE__ */ zt(e) ? (g = () => p(e), y = !0) : d(e) ? (b = !0, y = e.some((e) => /* @__PURE__ */ zt(e) || /* @__PURE__ */ Vt(e)), g = () => e.map((e) => {
		if (/* @__PURE__ */ Kt(e)) return e.value;
		if (/* @__PURE__ */ zt(e)) return p(e);
		if (h(e)) return f ? f(e, 2) : e();
	})) : g = h(e) ? n ? f ? () => f(e, 2) : e : () => {
		if (_) {
			Ue();
			try {
				_();
			} finally {
				We();
			}
		}
		let t = tn;
		tn = m;
		try {
			return f ? f(e, 3, [v]) : e(v);
		} finally {
			tn = t;
		}
	} : r, n && o) {
		let e = g, t = o === !0 ? Infinity : o;
		g = () => an(e(), t);
	}
	let x = Ee(), S = () => {
		m.stop(), x && x.active && c(x.effects, m);
	};
	if (s && n) {
		let e = n;
		n = (...t) => {
			let n = e(...t);
			return S(), n;
		};
	}
	let C = b ? Array(e.length).fill($t) : $t, w = (e) => {
		if (!(!(m.flags & 1) || !m.dirty && !e)) if (n) {
			let t = m.run();
			if (e || o || y || (b ? t.some((e, t) => ae(e, C[t])) : ae(t, C))) {
				_ && _();
				let e = tn;
				tn = m;
				try {
					let e = [
						t,
						C === $t ? void 0 : b && C[0] === $t ? [] : C,
						v
					];
					C = t, f ? f(n, 3, e) : n(...e);
				} finally {
					tn = e;
				}
			}
		} else m.run();
	};
	return u && u(w), m = new Oe(g), m.scheduler = l ? () => l(w, !1) : w, v = (e) => nn(e, !1, m), _ = m.onStop = () => {
		let e = en.get(m);
		if (e) {
			if (f) f(e, 4);
			else for (let t of e) t();
			en.delete(m);
		}
	}, n ? a ? w(!0) : C = m.run() : l ? l(w.bind(null, !0), !0) : m.run(), S.pause = m.pause.bind(m), S.resume = m.resume.bind(m), S.stop = S, S;
}
function an(e, t = Infinity, n) {
	if (t <= 0 || !v(e) || e.__v_skip || (n ||= /* @__PURE__ */ new Map(), (n.get(e) || 0) >= t)) return e;
	if (n.set(e, t), t--, /* @__PURE__ */ Kt(e)) an(e.value, t, n);
	else if (d(e)) for (let r = 0; r < e.length; r++) an(e[r], t, n);
	else if (p(e) || f(e)) e.forEach((e) => {
		an(e, t, n);
	});
	else if (C(e)) {
		for (let r in e) an(e[r], t, n);
		for (let r of Object.getOwnPropertySymbols(e)) Object.prototype.propertyIsEnumerable.call(e, r) && an(e[r], t, n);
	}
	return e;
}
//#endregion
//#region node_modules/@vue/runtime-core/dist/runtime-core.esm-bundler.js
function on(e, t, n, r) {
	try {
		return r ? e(...r) : e();
	} catch (e) {
		cn(e, t, n);
	}
}
function sn(e, t, n, r) {
	if (h(e)) {
		let i = on(e, t, n, r);
		return i && y(i) && i.catch((e) => {
			cn(e, t, n);
		}), i;
	}
	if (d(e)) {
		let i = [];
		for (let a = 0; a < e.length; a++) i.push(sn(e[a], t, n, r));
		return i;
	}
}
function cn(e, n, r, i = !0) {
	let a = n ? n.vnode : null, { errorHandler: o, throwUnhandledErrorInProduction: s } = n && n.appContext.config || t;
	if (n) {
		let t = n.parent, i = n.proxy, a = `https://vuejs.org/error-reference/#runtime-${r}`;
		for (; t;) {
			let n = t.ec;
			if (n) {
				for (let t = 0; t < n.length; t++) if (n[t](e, i, a) === !1) return;
			}
			t = t.parent;
		}
		if (o) {
			Ue(), on(o, null, 10, [
				e,
				i,
				a
			]), We();
			return;
		}
	}
	ln(e, r, a, i, s);
}
function ln(e, t, n, r = !0, i = !1) {
	if (i) throw e;
	console.error(e);
}
var un = [], dn = -1, fn = [], pn = null, mn = 0, hn = /* @__PURE__ */ Promise.resolve(), gn = null;
function _n(e) {
	let t = gn || hn;
	return e ? t.then(this ? e.bind(this) : e) : t;
}
function vn(e) {
	let t = dn + 1, n = un.length;
	for (; t < n;) {
		let r = t + n >>> 1, i = un[r], a = wn(i);
		a < e || a === e && i.flags & 2 ? t = r + 1 : n = r;
	}
	return t;
}
function yn(e) {
	if (!(e.flags & 1)) {
		let t = wn(e), n = un[un.length - 1];
		!n || !(e.flags & 2) && t >= wn(n) ? un.push(e) : un.splice(vn(t), 0, e), e.flags |= 1, bn();
	}
}
function bn() {
	gn ||= hn.then(Tn);
}
function xn(e) {
	d(e) ? fn.push(...e) : pn && e.id === -1 ? pn.splice(mn + 1, 0, e) : e.flags & 1 || (fn.push(e), e.flags |= 1), bn();
}
function Sn(e, t, n = dn + 1) {
	for (; n < un.length; n++) {
		let t = un[n];
		if (t && t.flags & 2) {
			if (e && t.id !== e.uid) continue;
			un.splice(n, 1), n--, t.flags & 4 && (t.flags &= -2), t(), t.flags & 4 || (t.flags &= -2);
		}
	}
}
function Cn(e) {
	if (fn.length) {
		let e = [...new Set(fn)].sort((e, t) => wn(e) - wn(t));
		if (fn.length = 0, pn) {
			pn.push(...e);
			return;
		}
		for (pn = e, mn = 0; mn < pn.length; mn++) {
			let e = pn[mn];
			e.flags & 4 && (e.flags &= -2), e.flags & 8 || e(), e.flags &= -2;
		}
		pn = null, mn = 0;
	}
}
var wn = (e) => e.id == null ? e.flags & 2 ? -1 : Infinity : e.id;
function Tn(e) {
	try {
		for (dn = 0; dn < un.length; dn++) {
			let e = un[dn];
			e && !(e.flags & 8) && (e.flags & 4 && (e.flags &= -2), on(e, e.i, e.i ? 15 : 14), e.flags & 4 || (e.flags &= -2));
		}
	} finally {
		for (; dn < un.length; dn++) {
			let e = un[dn];
			e && (e.flags &= -2);
		}
		dn = -1, un.length = 0, Cn(e), gn = null, (un.length || fn.length) && Tn(e);
	}
}
var En = null, Dn = null;
function On(e) {
	let t = En;
	return En = e, Dn = e && e.type.__scopeId || null, t;
}
function kn(e, t = En, n) {
	if (!t || e._n) return e;
	let r = (...n) => {
		r._d && ia(-1);
		let i = On(t), a = ea.length, o;
		try {
			o = e(...n);
		} finally {
			for (let e = ea.length; e > a; e--) na();
			On(i), r._d && ia(1);
		}
		return o;
	};
	return r._n = !0, r._c = !0, r._d = !0, r;
}
function I(e, n) {
	if (En === null) return e;
	let r = za(En), i = e.dirs ||= [];
	for (let e = 0; e < n.length; e++) {
		let [a, o, s, c = t] = n[e];
		a && (h(a) && (a = {
			mounted: a,
			updated: a
		}), a.deep && an(o), i.push({
			dir: a,
			instance: r,
			value: o,
			oldValue: void 0,
			arg: s,
			modifiers: c
		}));
	}
	return e;
}
function An(e, t, n, r) {
	let i = e.dirs, a = t && t.dirs;
	for (let o = 0; o < i.length; o++) {
		let s = i[o];
		a && (s.oldValue = a[o].value);
		let c = s.dir[r];
		c && (Ue(), sn(c, n, 8, [
			e.el,
			s,
			e,
			t
		]), We());
	}
}
function jn(e, t) {
	if (Ca) {
		let n = Ca.provides, r = Ca.parent && Ca.parent.provides;
		r === n && (n = Ca.provides = Object.create(r)), n[e] = t;
	}
}
function Mn(e, t, n = !1) {
	let r = wa();
	if (r || si) {
		let i = si ? si._context.provides : r ? r.parent == null || r.ce ? r.vnode.appContext && r.vnode.appContext.provides : r.parent.provides : void 0;
		if (i && e in i) return i[e];
		if (arguments.length > 1) return n && h(t) ? t.call(r && r.proxy) : t;
	}
}
var Nn = /* @__PURE__ */ Symbol.for("v-scx"), Pn = () => Mn(Nn);
function L(e, t, n) {
	return Fn(e, t, n);
}
function Fn(e, n, i = t) {
	let { immediate: a, deep: o, flush: c, once: l } = i, u = s({}, i), d = n && a || !n && c !== "post", f;
	if (Aa) {
		if (c === "sync") {
			let e = Pn();
			f = e.__watcherHandles ||= [];
		} else if (!d) {
			let e = () => {};
			return e.stop = r, e.resume = r, e.pause = r, e;
		}
	}
	let p = Ca;
	u.call = (e, t, n) => sn(e, p, t, n);
	let m = !1;
	c === "post" ? u.scheduler = (e) => {
		Ri(e, p && p.suspense);
	} : c !== "sync" && (m = !0, u.scheduler = (e, t) => {
		t ? e() : yn(e);
	}), u.augmentJob = (e) => {
		n && (e.flags |= 4), m && (e.flags |= 2, p && (e.id = p.uid, e.i = p));
	};
	let h = rn(e, n, u);
	return Aa && (f ? f.push(h) : d && h()), h;
}
function In(e, t, n) {
	let r = this.proxy, i = g(e) ? e.includes(".") ? Ln(r, e) : () => r[e] : e.bind(r, r), a;
	h(t) ? a = t : (a = t.handler, n = t);
	let o = Da(this), s = Fn(i, a.bind(r), n);
	return o(), s;
}
function Ln(e, t) {
	let n = t.split(".");
	return () => {
		let t = e;
		for (let e = 0; e < n.length && t; e++) t = t[n[e]];
		return t;
	};
}
var Rn = /* @__PURE__ */ new WeakMap(), zn = /* @__PURE__ */ Symbol("_vte"), Bn = (e) => e.__isTeleport, Vn = (e) => e && (e.disabled || e.disabled === ""), Hn = (e) => e && (e.defer || e.defer === ""), Un = (e) => typeof SVGElement < "u" && e instanceof SVGElement, Wn = (e) => typeof MathMLElement == "function" && e instanceof MathMLElement, Gn = (e, t) => {
	let n = e && e.to;
	return g(n) ? t ? t(n) : null : n;
}, Kn = {
	name: "Teleport",
	__isTeleport: !0,
	process(e, t, n, r, i, a, o, s, c, l) {
		let { mc: u, pc: d, pbc: f, o: { insert: p, querySelector: m, createText: h, createComment: g, parentNode: _ } } = l, v = Vn(t.props), { dynamicChildren: y } = t, b = (e, t, n) => {
			e.shapeFlag & 16 && u(e.children, t, n, i, a, o, s, c);
		}, x = (e = t) => {
			let n = Vn(e.props), r = e.target = Gn(e.props, m), a = Zn(r, e, h, p);
			r && (o !== "svg" && Un(r) ? o = "svg" : o !== "mathml" && Wn(r) && (o = "mathml"), i && i.isCE && (i.ce._teleportTargets || (i.ce._teleportTargets = /* @__PURE__ */ new Set())).add(r), n || (b(e, r, a), Xn(e, !1)));
		}, S = (e) => {
			let t = () => {
				if (Rn.get(e) === t) {
					if (Rn.delete(e), Vn(e.props)) {
						let t = _(e.el) || n;
						b(e, t, e.anchor), Xn(e, !0);
					}
					x(e);
				}
			};
			Rn.set(e, t), Ri(t, a);
		};
		if (e == null) {
			let e = t.el = h(""), i = t.anchor = h("");
			if (p(e, n, r), p(i, n, r), Hn(t.props) || a && a.pendingBranch) {
				S(t);
				return;
			}
			v && (b(t, n, i), Xn(t, !0)), x();
		} else {
			t.el = e.el;
			let r = t.anchor = e.anchor, u = Rn.get(e);
			if (u) {
				u.flags |= 8, Rn.delete(e), S(t);
				return;
			}
			t.targetStart = e.targetStart;
			let p = t.target = e.target, h = t.targetAnchor = e.targetAnchor, g = Vn(e.props), _ = g ? n : p, b = g ? r : h;
			if (o === "svg" || Un(p) ? o = "svg" : (o === "mathml" || Wn(p)) && (o = "mathml"), y ? (f(e.dynamicChildren, y, _, i, a, o, s), Wi(e, t, !0)) : c || d(e, t, _, b, i, a, o, s, !1), v) g ? t.props && e.props && t.props.to !== e.props.to && (t.props.to = e.props.to) : qn(t, n, r, l, 1);
			else if ((t.props && t.props.to) !== (e.props && e.props.to)) {
				let e = Gn(t.props, m);
				e && (t.target = e, qn(t, e, null, l, 0));
			} else g && qn(t, p, h, l, 1);
			Xn(t, v);
		}
	},
	remove(e, t, n, { um: r, o: { remove: i } }, a) {
		let { shapeFlag: o, children: s, anchor: c, targetStart: l, targetAnchor: u, target: d, props: f } = e, p = Vn(f), m = a || !p, h = Rn.get(e);
		if (h && (h.flags |= 8, Rn.delete(e)), d && (i(l), i(u)), a && i(c), !h && (p || d) && o & 16) for (let e = 0; e < s.length; e++) {
			let i = s[e];
			r(i, t, n, m, !!i.dynamicChildren);
		}
	},
	move: qn,
	hydrate: Jn
};
function qn(e, t, n, { o: { insert: r }, m: i }, a = 2) {
	a === 0 && r(e.targetAnchor, t, n);
	let { el: o, anchor: s, shapeFlag: c, children: l, props: u } = e, d = a === 2;
	if (d && r(o, t, n), !Rn.has(e) && (!d || Vn(u)) && c & 16) for (let e = 0; e < l.length; e++) i(l[e], t, n, 2);
	d && r(s, t, n);
}
function Jn(e, t, n, r, i, a, { o: { nextSibling: o, parentNode: s, querySelector: c, insert: l, createText: u } }, d) {
	function f(e, n) {
		let r = n;
		for (; r;) {
			if (r && r.nodeType === 8) {
				if (r.data === "teleport start anchor") t.targetStart = r;
				else if (r.data === "teleport anchor") {
					t.targetAnchor = r, e._lpa = t.targetAnchor && o(t.targetAnchor);
					break;
				}
			}
			r = o(r);
		}
	}
	function p(e, t) {
		t.anchor = d(o(e), t, s(e), n, r, i, a);
	}
	let m = t.target = Gn(t.props, c), h = Vn(t.props);
	if (m) {
		let c = m._lpa || m.firstChild;
		t.shapeFlag & 16 && (h ? (p(e, t), f(m, c), t.targetAnchor || Zn(m, t, u, l, s(e) === m ? e : null)) : (t.anchor = o(e), f(m, c), t.targetAnchor || Zn(m, t, u, l), d(c && o(c), t, m, n, r, i, a))), Xn(t, h);
	} else h && t.shapeFlag & 16 && (p(e, t), t.targetStart = e, t.targetAnchor = o(e));
	return t.anchor && o(t.anchor);
}
var Yn = Kn;
function Xn(e, t) {
	let n = e.ctx;
	if (n && n.ut) {
		let r, i;
		for (t ? (r = e.el, i = e.anchor) : (r = e.targetStart, i = e.targetAnchor); r && r !== i;) r.nodeType === 1 && r.setAttribute("data-v-owner", n.uid), r = r.nextSibling;
		n.ut();
	}
}
function Zn(e, t, n, r, i = null) {
	let a = t.targetStart = n(""), o = t.targetAnchor = n("");
	return a[zn] = o, e && (r(a, e, i), r(o, e, i)), o;
}
var Qn = /* @__PURE__ */ Symbol("_leaveCb"), $n = /* @__PURE__ */ Symbol("_enterCb");
function er() {
	let e = {
		isMounted: !1,
		isLeaving: !1,
		isUnmounting: !1,
		leavingVNodes: /* @__PURE__ */ new Map()
	};
	return Or(() => {
		e.isMounted = !0;
	}), jr(() => {
		e.isUnmounting = !0;
	}), e;
}
var tr = [Function, Array], nr = {
	mode: String,
	appear: Boolean,
	persisted: Boolean,
	onBeforeEnter: tr,
	onEnter: tr,
	onAfterEnter: tr,
	onEnterCancelled: tr,
	onBeforeLeave: tr,
	onLeave: tr,
	onAfterLeave: tr,
	onLeaveCancelled: tr,
	onBeforeAppear: tr,
	onAppear: tr,
	onAfterAppear: tr,
	onAppearCancelled: tr
}, rr = (e) => {
	let t = e.subTree;
	return t.component ? rr(t.component) : t;
}, ir = {
	name: "BaseTransition",
	props: nr,
	setup(e, { slots: t }) {
		let n = wa(), r = er();
		return () => {
			let i = t.default && fr(t.default(), !0), a = i && i.length ? ar(i) : n.subTree ? G() : void 0;
			if (!a) return;
			let o = /* @__PURE__ */ N(e), { mode: s } = o;
			if (r.isLeaving) return lr(a);
			let c = ur(a);
			if (!c) return lr(a);
			let l = cr(c, o, r, n, (e) => l = e);
			c.type !== Qi && dr(c, l);
			let u = n.subTree && ur(n.subTree);
			if (u && u.type !== Qi && !ca(u, c) && rr(n).type !== Qi) {
				let e = cr(u, o, r, n);
				if (dr(u, e), s === "out-in" && c.type !== Qi) return r.isLeaving = !0, e.afterLeave = () => {
					r.isLeaving = !1, n.job.flags & 8 || n.update(), delete e.afterLeave, u = void 0;
				}, lr(a);
				s === "in-out" && c.type !== Qi ? e.delayLeave = (e, t, n) => {
					let i = sr(r, u);
					i[String(u.key)] = u, e[Qn] = () => {
						t(), e[Qn] = void 0, delete l.delayedLeave, u = void 0;
					}, l.delayedLeave = () => {
						n(), delete l.delayedLeave, u = void 0;
					};
				} : u = void 0;
			} else u &&= void 0;
			return a;
		};
	}
};
function ar(e) {
	let t = e[0];
	if (e.length > 1) {
		for (let n of e) if (n.type !== Qi) {
			t = n;
			break;
		}
	}
	return t;
}
var or = ir;
function sr(e, t) {
	let { leavingVNodes: n } = e, r = n.get(t.type);
	return r || (r = /* @__PURE__ */ Object.create(null), n.set(t.type, r)), r;
}
function cr(e, t, n, r, i) {
	let { appear: a, mode: o, persisted: s = !1, onBeforeEnter: c, onEnter: l, onAfterEnter: u, onEnterCancelled: f, onBeforeLeave: p, onLeave: m, onAfterLeave: h, onLeaveCancelled: g, onBeforeAppear: _, onAppear: v, onAfterAppear: y, onAppearCancelled: b } = t, x = String(e.key), S = sr(n, e), C = (e, t) => {
		e && sn(e, r, 9, t);
	}, w = (e, t) => {
		let n = t[1];
		C(e, t), d(e) ? e.every((e) => e.length <= 1) && n() : e.length <= 1 && n();
	}, ee = {
		mode: o,
		persisted: s,
		beforeEnter(t) {
			let r = c;
			if (!n.isMounted) if (a) r = _ || c;
			else return;
			t[Qn] && t[Qn](!0);
			let i = S[x];
			i && ca(e, i) && i.el[Qn] && i.el[Qn](), C(r, [t]);
		},
		enter(t) {
			if (S[x] === e) return;
			let r = l, i = u, o = f;
			if (!n.isMounted) if (a) r = v || l, i = y || u, o = b || f;
			else return;
			let s = !1;
			t[$n] = (e) => {
				s || (s = !0, C(e ? o : i, [t]), ee.delayedLeave && ee.delayedLeave(), t[$n] = void 0);
			};
			let c = t[$n].bind(null, !1);
			r ? w(r, [t, c]) : c();
		},
		leave(t, r) {
			let i = String(e.key);
			if (t[$n] && t[$n](!0), n.isUnmounting) return r();
			C(p, [t]);
			let a = !1;
			t[Qn] = (n) => {
				a || (a = !0, r(), C(n ? g : h, [t]), t[Qn] = void 0, S[i] === e && delete S[i]);
			};
			let o = t[Qn].bind(null, !1);
			S[i] = e, m ? w(m, [t, o]) : o();
		},
		clone(e) {
			let a = cr(e, t, n, r, i);
			return i && i(a), a;
		}
	};
	return ee;
}
function lr(e) {
	if (br(e)) return e = pa(e), e.children = null, e;
}
function ur(e) {
	if (!br(e)) return Bn(e.type) && e.children ? ar(e.children) : e;
	if (e.component) return e.component.subTree;
	let { shapeFlag: t, children: n } = e;
	if (n) {
		if (t & 16) return n[0];
		if (t & 32 && h(n.default)) return n.default();
	}
}
function dr(e, t) {
	e.shapeFlag & 6 && e.component ? (e.transition = t, dr(e.component.subTree, t)) : e.shapeFlag & 128 ? (e.ssContent.transition = t.clone(e.ssContent), e.ssFallback.transition = t.clone(e.ssFallback)) : e.transition = t;
}
function fr(e, t = !1, n) {
	let r = [], i = 0;
	for (let a = 0; a < e.length; a++) {
		let o = e[a], s = n == null ? o.key : String(n) + String(o.key == null ? a : o.key);
		o.type === z ? (o.patchFlag & 128 && i++, r = r.concat(fr(o.children, t, s))) : (t || o.type !== Qi) && r.push(s == null ? o : pa(o, { key: s }));
	}
	if (i > 1) for (let e = 0; e < r.length; e++) r[e].patchFlag = -2;
	return r;
}
// @__NO_SIDE_EFFECTS__
function pr(e, t) {
	return h(e) ? /* @__PURE__ */ s({ name: e.name }, t, { setup: e }) : e;
}
function mr(e) {
	e.ids = [
		e.ids[0] + e.ids[2]++ + "-",
		0,
		0
	];
}
function hr(e, t) {
	let n;
	return !!((n = Object.getOwnPropertyDescriptor(e, t)) && !n.configurable);
}
var gr = /* @__PURE__ */ new WeakMap();
function _r(e, n, r, a, o = !1) {
	if (d(e)) {
		e.forEach((e, t) => _r(e, n && (d(n) ? n[t] : n), r, a, o));
		return;
	}
	if (yr(a) && !o) {
		a.shapeFlag & 512 && a.type.__asyncResolved && a.component.subTree.component && _r(e, n, r, a.component.subTree);
		return;
	}
	let s = a.shapeFlag & 4 ? za(a.component) : a.el, l = o ? null : s, { i: f, r: p } = e, m = n && n.r, _ = f.refs === t ? f.refs = {} : f.refs, v = f.setupState, y = /* @__PURE__ */ N(v), b = v === t ? i : (e) => !hr(_, e) && u(y, e), x = (e, t) => !(t && hr(_, t));
	if (m != null && m !== p) {
		if (vr(n), g(m)) _[m] = null, b(m) && (v[m] = null);
		else if (/* @__PURE__ */ Kt(m)) {
			let e = n;
			x(m, e.k) && (m.value = null), e.k && (_[e.k] = null);
		}
	}
	if (h(p)) on(p, f, 12, [l, _]);
	else {
		let t = g(p), n = /* @__PURE__ */ Kt(p);
		if (t || n) {
			let i = () => {
				if (e.f) {
					let n = t ? b(p) ? v[p] : _[p] : x(p) || !e.k ? p.value : _[e.k];
					if (o) d(n) && c(n, s);
					else if (d(n)) n.includes(s) || n.push(s);
					else if (t) _[p] = [s], b(p) && (v[p] = _[p]);
					else {
						let t = [s];
						x(p, e.k) && (p.value = t), e.k && (_[e.k] = t);
					}
				} else t ? (_[p] = l, b(p) && (v[p] = l)) : n && (x(p, e.k) && (p.value = l), e.k && (_[e.k] = l));
			};
			if (l) {
				let t = () => {
					i(), gr.delete(e);
				};
				t.id = -1, gr.set(e, t), Ri(t, r);
			} else vr(e), i();
		}
	}
}
function vr(e) {
	let t = gr.get(e);
	t && (t.flags |= 8, gr.delete(e));
}
ue().requestIdleCallback, ue().cancelIdleCallback;
var yr = (e) => !!e.type.__asyncLoader, br = (e) => e.type.__isKeepAlive;
function xr(e, t) {
	Cr(e, "a", t);
}
function Sr(e, t) {
	Cr(e, "da", t);
}
function Cr(e, t, n = Ca) {
	let r = e.__wdc ||= () => {
		let t = n;
		for (; t;) {
			if (t.isDeactivated) return;
			t = t.parent;
		}
		return e();
	};
	if (Tr(t, r, n), n) {
		let e = n.parent;
		for (; e && e.parent;) br(e.parent.vnode) && wr(r, t, n, e), e = e.parent;
	}
}
function wr(e, t, n, r) {
	let i = Tr(t, e, r, !0);
	Mr(() => {
		c(r[t], i);
	}, n);
}
function Tr(e, t, n = Ca, r = !1) {
	if (n) {
		let i = n[e] || (n[e] = []), a = t.__weh ||= (...r) => {
			Ue();
			let i = Da(n), a = sn(t, n, e, r);
			return i(), We(), a;
		};
		return r ? i.unshift(a) : i.push(a), a;
	}
}
var Er = (e) => (t, n = Ca) => {
	(!Aa || e === "sp") && Tr(e, (...e) => t(...e), n);
}, Dr = Er("bm"), Or = Er("m"), kr = Er("bu"), Ar = Er("u"), jr = Er("bum"), Mr = Er("um"), Nr = Er("sp"), Pr = Er("rtg"), Fr = Er("rtc");
function Ir(e, t = Ca) {
	Tr("ec", e, t);
}
var Lr = /* @__PURE__ */ Symbol.for("v-ndc");
function R(e, t, n, r) {
	let i, a = n && n[r], o = d(e);
	if (o || g(e)) {
		let n = o && /* @__PURE__ */ zt(e), r = !1, s = !1;
		n && (r = !/* @__PURE__ */ Vt(e), s = /* @__PURE__ */ Bt(e), e = rt(e)), i = Array(e.length);
		for (let n = 0, o = e.length; n < o; n++) i[n] = t(r ? s ? Gt(Wt(e[n])) : Wt(e[n]) : e[n], n, void 0, a && a[n]);
	} else if (typeof e == "number") {
		i = Array(e);
		for (let n = 0; n < e; n++) i[n] = t(n + 1, n, void 0, a && a[n]);
	} else if (v(e)) if (e[Symbol.iterator]) i = Array.from(e, (e, n) => t(e, n, void 0, a && a[n]));
	else {
		let n = Object.keys(e);
		i = Array(n.length);
		for (let r = 0, o = n.length; r < o; r++) {
			let o = n[r];
			i[r] = t(e[o], o, r, a && a[r]);
		}
	}
	else i = [];
	return n && (n[r] = i), i;
}
var Rr = (e) => e ? ka(e) ? za(e) : Rr(e.parent) : null, zr = /* @__PURE__ */ s(/* @__PURE__ */ Object.create(null), {
	$: (e) => e,
	$el: (e) => e.vnode.el,
	$data: (e) => e.data,
	$props: (e) => e.props,
	$attrs: (e) => e.attrs,
	$slots: (e) => e.slots,
	$refs: (e) => e.refs,
	$parent: (e) => Rr(e.parent),
	$root: (e) => Rr(e.root),
	$host: (e) => e.ce,
	$emit: (e) => e.emit,
	$options: (e) => Jr(e),
	$forceUpdate: (e) => e.f ||= () => {
		yn(e.update);
	},
	$nextTick: (e) => e.n ||= _n.bind(e.proxy),
	$watch: (e) => In.bind(e)
}), Br = (e, n) => e !== t && !e.__isScriptSetup && u(e, n), Vr = {
	get({ _: e }, n) {
		if (n === "__v_skip") return !0;
		let { ctx: r, setupState: i, data: a, props: o, accessCache: s, type: c, appContext: l } = e;
		if (n[0] !== "$") {
			let e = s[n];
			if (e !== void 0) switch (e) {
				case 1: return i[n];
				case 2: return a[n];
				case 4: return r[n];
				case 3: return o[n];
			}
			else if (Br(i, n)) return s[n] = 1, i[n];
			else if (a !== t && u(a, n)) return s[n] = 2, a[n];
			else if (u(o, n)) return s[n] = 3, o[n];
			else if (r !== t && u(r, n)) return s[n] = 4, r[n];
			else Ur && (s[n] = 0);
		}
		let d = zr[n], f, p;
		if (d) return n === "$attrs" && et(e.attrs, "get", ""), d(e);
		if ((f = c.__cssModules) && (f = f[n])) return f;
		if (r !== t && u(r, n)) return s[n] = 4, r[n];
		if (p = l.config.globalProperties, u(p, n)) return p[n];
	},
	set({ _: e }, n, r) {
		let { data: i, setupState: a, ctx: o } = e;
		return Br(a, n) ? (a[n] = r, !0) : i !== t && u(i, n) ? (i[n] = r, !0) : u(e.props, n) || n[0] === "$" && n.slice(1) in e ? !1 : (o[n] = r, !0);
	},
	has({ _: { data: e, setupState: n, accessCache: r, ctx: i, appContext: a, props: o, type: s } }, c) {
		let l;
		return !!(r[c] || e !== t && c[0] !== "$" && u(e, c) || Br(n, c) || u(o, c) || u(i, c) || u(zr, c) || u(a.config.globalProperties, c) || (l = s.__cssModules) && l[c]);
	},
	defineProperty(e, t, n) {
		return n.get == null ? u(n, "value") && this.set(e, t, n.value, null) : e._.accessCache[t] = 0, Reflect.defineProperty(e, t, n);
	}
};
function Hr(e) {
	return d(e) ? e.reduce((e, t) => (e[t] = null, e), {}) : e;
}
var Ur = !0;
function Wr(e) {
	let t = Jr(e), n = e.proxy, i = e.ctx;
	Ur = !1, t.beforeCreate && Kr(t.beforeCreate, e, "bc");
	let { data: a, computed: o, methods: s, watch: c, provide: l, inject: u, created: f, beforeMount: p, mounted: m, beforeUpdate: g, updated: _, activated: y, deactivated: b, beforeDestroy: x, beforeUnmount: S, destroyed: C, unmounted: w, render: ee, renderTracked: te, renderTriggered: T, errorCaptured: E, serverPrefetch: ne, expose: D, inheritAttrs: re, components: ie, directives: ae, filters: oe } = t;
	if (u && Gr(u, i, null), s) for (let e in s) {
		let t = s[e];
		h(t) && (i[e] = t.bind(n));
	}
	if (a) {
		let t = a.call(n, n);
		v(t) && (e.data = /* @__PURE__ */ Ft(t));
	}
	if (Ur = !0, o) for (let e in o) {
		let t = o[e], a = K({
			get: h(t) ? t.bind(n, n) : h(t.get) ? t.get.bind(n, n) : r,
			set: !h(t) && h(t.set) ? t.set.bind(n) : r
		});
		Object.defineProperty(i, e, {
			enumerable: !0,
			configurable: !0,
			get: () => a.value,
			set: (e) => a.value = e
		});
	}
	if (c) for (let e in c) qr(c[e], i, n, e);
	if (l) {
		let e = h(l) ? l.call(n) : l;
		Reflect.ownKeys(e).forEach((t) => {
			jn(t, e[t]);
		});
	}
	f && Kr(f, e, "c");
	function O(e, t) {
		d(t) ? t.forEach((t) => e(t.bind(n))) : t && e(t.bind(n));
	}
	if (O(Dr, p), O(Or, m), O(kr, g), O(Ar, _), O(xr, y), O(Sr, b), O(Ir, E), O(Fr, te), O(Pr, T), O(jr, S), O(Mr, w), O(Nr, ne), d(D)) if (D.length) {
		let t = e.exposed ||= {};
		D.forEach((e) => {
			Object.defineProperty(t, e, {
				get: () => n[e],
				set: (t) => n[e] = t,
				enumerable: !0
			});
		});
	} else e.exposed ||= {};
	ee && e.render === r && (e.render = ee), re != null && (e.inheritAttrs = re), ie && (e.components = ie), ae && (e.directives = ae), ne && mr(e);
}
function Gr(e, t, n = r) {
	d(e) && (e = $r(e));
	for (let n in e) {
		let r = e[n], i;
		i = v(r) ? "default" in r ? Mn(r.from || n, r.default, !0) : Mn(r.from || n) : Mn(r), /* @__PURE__ */ Kt(i) ? Object.defineProperty(t, n, {
			enumerable: !0,
			configurable: !0,
			get: () => i.value,
			set: (e) => i.value = e
		}) : t[n] = i;
	}
}
function Kr(e, t, n) {
	sn(d(e) ? e.map((e) => e.bind(t.proxy)) : e.bind(t.proxy), t, n);
}
function qr(e, t, n, r) {
	let i = r.includes(".") ? Ln(n, r) : () => n[r];
	if (g(e)) {
		let n = t[e];
		h(n) && L(i, n);
	} else if (h(e)) L(i, e.bind(n));
	else if (v(e)) if (d(e)) e.forEach((e) => qr(e, t, n, r));
	else {
		let r = h(e.handler) ? e.handler.bind(n) : t[e.handler];
		h(r) && L(i, r, e);
	}
}
function Jr(e) {
	let t = e.type, { mixins: n, extends: r } = t, { mixins: i, optionsCache: a, config: { optionMergeStrategies: o } } = e.appContext, s = a.get(t), c;
	return s ? c = s : !i.length && !n && !r ? c = t : (c = {}, i.length && i.forEach((e) => Yr(c, e, o, !0)), Yr(c, t, o)), v(t) && a.set(t, c), c;
}
function Yr(e, t, n, r = !1) {
	let { mixins: i, extends: a } = t;
	a && Yr(e, a, n, !0), i && i.forEach((t) => Yr(e, t, n, !0));
	for (let i in t) if (!(r && i === "expose")) {
		let r = Xr[i] || n && n[i];
		e[i] = r ? r(e[i], t[i]) : t[i];
	}
	return e;
}
var Xr = {
	data: Zr,
	props: ni,
	emits: ni,
	methods: ti,
	computed: ti,
	beforeCreate: ei,
	created: ei,
	beforeMount: ei,
	mounted: ei,
	beforeUpdate: ei,
	updated: ei,
	beforeDestroy: ei,
	beforeUnmount: ei,
	destroyed: ei,
	unmounted: ei,
	activated: ei,
	deactivated: ei,
	errorCaptured: ei,
	serverPrefetch: ei,
	components: ti,
	directives: ti,
	watch: ri,
	provide: Zr,
	inject: Qr
};
function Zr(e, t) {
	return t ? e ? function() {
		return s(h(e) ? e.call(this, this) : e, h(t) ? t.call(this, this) : t);
	} : t : e;
}
function Qr(e, t) {
	return ti($r(e), $r(t));
}
function $r(e) {
	if (d(e)) {
		let t = {};
		for (let n = 0; n < e.length; n++) t[e[n]] = e[n];
		return t;
	}
	return e;
}
function ei(e, t) {
	return e ? [...new Set([].concat(e, t))] : t;
}
function ti(e, t) {
	return e ? s(/* @__PURE__ */ Object.create(null), e, t) : t;
}
function ni(e, t) {
	return e ? d(e) && d(t) ? [.../* @__PURE__ */ new Set([...e, ...t])] : s(/* @__PURE__ */ Object.create(null), Hr(e), Hr(t ?? {})) : t;
}
function ri(e, t) {
	if (!e) return t;
	if (!t) return e;
	let n = s(/* @__PURE__ */ Object.create(null), e);
	for (let r in t) n[r] = ei(e[r], t[r]);
	return n;
}
function ii() {
	return {
		app: null,
		config: {
			isNativeTag: i,
			performance: !1,
			globalProperties: {},
			optionMergeStrategies: {},
			errorHandler: void 0,
			warnHandler: void 0,
			compilerOptions: {}
		},
		mixins: [],
		components: {},
		directives: {},
		provides: /* @__PURE__ */ Object.create(null),
		optionsCache: /* @__PURE__ */ new WeakMap(),
		propsCache: /* @__PURE__ */ new WeakMap(),
		emitsCache: /* @__PURE__ */ new WeakMap()
	};
}
var ai = 0;
function oi(e, t) {
	return function(n, r = null) {
		h(n) || (n = s({}, n)), r != null && !v(r) && (r = null);
		let i = ii(), a = /* @__PURE__ */ new WeakSet(), o = [], c = !1, l = i.app = {
			_uid: ai++,
			_component: n,
			_props: r,
			_container: null,
			_context: i,
			_instance: null,
			version: Ha,
			get config() {
				return i.config;
			},
			set config(e) {},
			use(e, ...t) {
				return a.has(e) || (e && h(e.install) ? (a.add(e), e.install(l, ...t)) : h(e) && (a.add(e), e(l, ...t))), l;
			},
			mixin(e) {
				return i.mixins.includes(e) || i.mixins.push(e), l;
			},
			component(e, t) {
				return t ? (i.components[e] = t, l) : i.components[e];
			},
			directive(e, t) {
				return t ? (i.directives[e] = t, l) : i.directives[e];
			},
			mount(a, o, s) {
				if (!c) {
					let u = l._ceVNode || U(n, r);
					return u.appContext = i, s === !0 ? s = "svg" : s === !1 && (s = void 0), o && t ? t(u, a) : e(u, a, s), c = !0, l._container = a, a.__vue_app__ = l, za(u.component);
				}
			},
			onUnmount(e) {
				o.push(e);
			},
			unmount() {
				c && (sn(o, l._instance, 16), e(null, l._container), delete l._container.__vue_app__);
			},
			provide(e, t) {
				return i.provides[e] = t, l;
			},
			runWithContext(e) {
				let t = si;
				si = l;
				try {
					return e();
				} finally {
					si = t;
				}
			}
		};
		return l;
	};
}
var si = null, ci = (e, t) => t === "modelValue" || t === "model-value" ? e.modelModifiers : e[`${t}Modifiers`] || e[`${E(t)}Modifiers`] || e[`${D(t)}Modifiers`];
function li(e, n, ...r) {
	if (e.isUnmounted) return;
	let i = e.vnode.props || t, a = r, o = n.startsWith("update:"), s = o && ci(i, n.slice(7));
	s && (s.trim && (a = r.map((e) => g(e) ? e.trim() : e)), s.number && (a = r.map(se)));
	let c, l = i[c = ie(n)] || i[c = ie(E(n))];
	!l && o && (l = i[c = ie(D(n))]), l && sn(l, e, 6, a);
	let u = i[c + "Once"];
	if (u) {
		if (!e.emitted) e.emitted = {};
		else if (e.emitted[c]) return;
		e.emitted[c] = !0, sn(u, e, 6, a);
	}
}
var ui = /* @__PURE__ */ new WeakMap();
function di(e, t, n = !1) {
	let r = n ? ui : t.emitsCache, i = r.get(e);
	if (i !== void 0) return i;
	let a = e.emits, o = {}, c = !1;
	if (!h(e)) {
		let r = (e) => {
			let n = di(e, t, !0);
			n && (c = !0, s(o, n));
		};
		!n && t.mixins.length && t.mixins.forEach(r), e.extends && r(e.extends), e.mixins && e.mixins.forEach(r);
	}
	return !a && !c ? (v(e) && r.set(e, null), null) : (d(a) ? a.forEach((e) => o[e] = null) : s(o, a), v(e) && r.set(e, o), o);
}
function fi(e, t) {
	return !e || !a(t) ? !1 : (t = t.slice(2), t = t === "Once" ? t : t.replace(/Once$/, ""), u(e, t[0].toLowerCase() + t.slice(1)) || u(e, D(t)) || u(e, t));
}
function pi(e) {
	let { type: t, vnode: n, proxy: r, withProxy: i, propsOptions: [a], slots: s, attrs: c, emit: l, render: u, renderCache: d, props: f, data: p, setupState: m, ctx: h, inheritAttrs: g } = e, _ = On(e), v, y;
	try {
		if (n.shapeFlag & 4) {
			let e = i || r, t = e;
			v = ha(u.call(t, e, d, f, m, p, h)), y = c;
		} else {
			let e = t;
			v = ha(e.length > 1 ? e(f, {
				attrs: c,
				slots: s,
				emit: l
			}) : e(f, null)), y = t.props ? c : mi(c);
		}
	} catch (t) {
		ea.length = 0, cn(t, e, 1), v = U(Qi);
	}
	let b = v;
	if (y && g !== !1) {
		let e = Object.keys(y), { shapeFlag: t } = b;
		e.length && t & 7 && (a && e.some(o) && (y = hi(y, a)), b = pa(b, y, !1, !0));
	}
	return n.dirs && (b = pa(b, null, !1, !0), b.dirs = b.dirs ? b.dirs.concat(n.dirs) : n.dirs), n.transition && dr(b, n.transition), v = b, On(_), v;
}
var mi = (e) => {
	let t;
	for (let n in e) (n === "class" || n === "style" || a(n)) && ((t ||= {})[n] = e[n]);
	return t;
}, hi = (e, t) => {
	let n = {};
	for (let r in e) (!o(r) || !(r.slice(9) in t)) && (n[r] = e[r]);
	return n;
};
function gi(e, t, n) {
	let { props: r, children: i, component: a } = e, { props: o, children: s, patchFlag: c } = t, l = a.emitsOptions;
	if (t.dirs || t.transition) return !0;
	if (n && c >= 0) {
		if (c & 1024) return !0;
		if (c & 16) return r ? _i(r, o, l) : !!o;
		if (c & 8) {
			let e = t.dynamicProps;
			for (let t = 0; t < e.length; t++) {
				let n = e[t];
				if (vi(o, r, n) && !fi(l, n)) return !0;
			}
		}
	} else return (i || s) && (!s || !s.$stable) ? !0 : r === o ? !1 : r ? !o || _i(r, o, l) : !!o;
	return !1;
}
function _i(e, t, n) {
	let r = Object.keys(t);
	if (r.length !== Object.keys(e).length) return !0;
	for (let i = 0; i < r.length; i++) {
		let a = r[i];
		if (vi(t, e, a) && !fi(n, a)) return !0;
	}
	return !1;
}
function vi(e, t, n) {
	let r = e[n], i = t[n];
	return n === "style" && v(r) && v(i) ? !be(r, i) : r !== i;
}
function yi({ vnode: e, parent: t, suspense: n }, r) {
	for (; t;) {
		let n = t.subTree;
		if (n.suspense && n.suspense.activeBranch === e && (n.suspense.vnode.el = n.el = r, e = n), n === e) (e = t.vnode).el = r, t = t.parent;
		else break;
	}
	n && n.activeBranch === e && (n.vnode.el = r);
}
var bi = {}, xi = () => Object.create(bi), Si = (e) => Object.getPrototypeOf(e) === bi;
function Ci(e, t, n, r = !1) {
	let i = {}, a = xi();
	e.propsDefaults = /* @__PURE__ */ Object.create(null), Ti(e, t, i, a);
	for (let t in e.propsOptions[0]) t in i || (i[t] = void 0);
	e.props = n ? r ? i : /* @__PURE__ */ It(i) : e.type.props ? i : a, e.attrs = a;
}
function wi(e, t, n, r) {
	let { props: i, attrs: a, vnode: { patchFlag: o } } = e, s = /* @__PURE__ */ N(i), [c] = e.propsOptions, l = !1;
	if ((r || o > 0) && !(o & 16)) {
		if (o & 8) {
			let n = e.vnode.dynamicProps;
			for (let r = 0; r < n.length; r++) {
				let o = n[r];
				if (fi(e.emitsOptions, o)) continue;
				let d = t[o];
				if (c) if (u(a, o)) d !== a[o] && (a[o] = d, l = !0);
				else {
					let t = E(o);
					i[t] = Ei(c, s, t, d, e, !1);
				}
				else d !== a[o] && (a[o] = d, l = !0);
			}
		}
	} else {
		Ti(e, t, i, a) && (l = !0);
		let r;
		for (let a in s) (!t || !u(t, a) && ((r = D(a)) === a || !u(t, r))) && (c ? n && (n[a] !== void 0 || n[r] !== void 0) && (i[a] = Ei(c, s, a, void 0, e, !0)) : delete i[a]);
		if (a !== s) for (let e in a) (!t || !u(t, e)) && (delete a[e], l = !0);
	}
	l && tt(e.attrs, "set", "");
}
function Ti(e, n, r, i) {
	let [a, o] = e.propsOptions, s = !1, c;
	if (n) for (let t in n) {
		if (ee(t)) continue;
		let l = n[t], d;
		a && u(a, d = E(t)) ? !o || !o.includes(d) ? r[d] = l : (c ||= {})[d] = l : fi(e.emitsOptions, t) || (!(t in i) || l !== i[t]) && (i[t] = l, s = !0);
	}
	if (o) {
		let n = /* @__PURE__ */ N(r), i = c || t;
		for (let t = 0; t < o.length; t++) {
			let s = o[t];
			r[s] = Ei(a, n, s, i[s], e, !u(i, s));
		}
	}
	return s;
}
function Ei(e, t, n, r, i, a) {
	let o = e[n];
	if (o != null) {
		let e = u(o, "default");
		if (e && r === void 0) {
			let e = o.default;
			if (o.type !== Function && !o.skipFactory && h(e)) {
				let { propsDefaults: a } = i;
				if (n in a) r = a[n];
				else {
					let o = Da(i);
					r = a[n] = e.call(null, t), o();
				}
			} else r = e;
			i.ce && i.ce._setProp(n, r);
		}
		o[0] && (a && !e ? r = !1 : o[1] && (r === "" || r === D(n)) && (r = !0));
	}
	return r;
}
var Di = /* @__PURE__ */ new WeakMap();
function Oi(e, r, i = !1) {
	let a = i ? Di : r.propsCache, o = a.get(e);
	if (o) return o;
	let c = e.props, l = {}, f = [], p = !1;
	if (!h(e)) {
		let t = (e) => {
			p = !0;
			let [t, n] = Oi(e, r, !0);
			s(l, t), n && f.push(...n);
		};
		!i && r.mixins.length && r.mixins.forEach(t), e.extends && t(e.extends), e.mixins && e.mixins.forEach(t);
	}
	if (!c && !p) return v(e) && a.set(e, n), n;
	if (d(c)) for (let e = 0; e < c.length; e++) {
		let n = E(c[e]);
		ki(n) && (l[n] = t);
	}
	else if (c) for (let e in c) {
		let t = E(e);
		if (ki(t)) {
			let n = c[e], r = l[t] = d(n) || h(n) ? { type: n } : s({}, n), i = r.type, a = !1, o = !0;
			if (d(i)) for (let e = 0; e < i.length; ++e) {
				let t = i[e], n = h(t) && t.name;
				if (n === "Boolean") {
					a = !0;
					break;
				}
				n === "String" && (o = !1);
			}
			else a = h(i) && i.name === "Boolean";
			r[0] = a, r[1] = o, (a || u(r, "default")) && f.push(t);
		}
	}
	let m = [l, f];
	return v(e) && a.set(e, m), m;
}
function ki(e) {
	return e[0] !== "$" && !ee(e);
}
var Ai = (e) => e === "_" || e === "_ctx" || e === "$stable", ji = (e) => d(e) ? e.map(ha) : [ha(e)], Mi = (e, t, n) => {
	if (t._n) return t;
	let r = kn((...e) => ji(t(...e)), n);
	return r._c = !1, r;
}, Ni = (e, t, n) => {
	let r = e._ctx;
	for (let n in e) {
		if (Ai(n)) continue;
		let i = e[n];
		if (h(i)) t[n] = Mi(n, i, r);
		else if (i != null) {
			let e = ji(i);
			t[n] = () => e;
		}
	}
}, Pi = (e, t) => {
	let n = ji(t);
	e.slots.default = () => n;
}, Fi = (e, t, n) => {
	for (let r in t) (n || !Ai(r)) && (e[r] = t[r]);
}, Ii = (e, t, n) => {
	let r = e.slots = xi();
	if (e.vnode.shapeFlag & 32) {
		let e = t._;
		e ? (Fi(r, t, n), n && O(r, "_", e, !0)) : Ni(t, r);
	} else t && Pi(e, t);
}, Li = (e, n, r) => {
	let { vnode: i, slots: a } = e, o = !0, s = t;
	if (i.shapeFlag & 32) {
		let e = n._;
		e ? r && e === 1 ? o = !1 : Fi(a, n, r) : (o = !n.$stable, Ni(n, a)), s = n;
	} else n && (Pi(e, n), s = { default: 1 });
	if (o) for (let e in a) !Ai(e) && s[e] == null && delete a[e];
}, Ri = Xi;
function zi(e) {
	return Bi(e);
}
function Bi(e, i) {
	let a = ue();
	a.__VUE__ = !0;
	let { insert: o, remove: s, patchProp: c, createElement: l, createText: u, createComment: d, setText: f, setElementText: p, parentNode: m, nextSibling: h, setScopeId: g = r, insertStaticContent: _ } = e, v = (e, t, n, r = null, i = null, a = null, o = void 0, s = null, c = !!t.dynamicChildren) => {
		if (e === t) return;
		e && !ca(e, t) && (r = ye(e), he(e, i, a, !0), e = null), t.patchFlag === -2 && (c = !1, t.dynamicChildren = null);
		let { type: l, ref: u, shapeFlag: d } = t;
		switch (l) {
			case Zi:
				y(e, t, n, r);
				break;
			case Qi:
				b(e, t, n, r);
				break;
			case $i:
				e ?? x(t, n, r, o);
				break;
			case z:
				ie(e, t, n, r, i, a, o, s, c);
				break;
			default: d & 1 ? w(e, t, n, r, i, a, o, s, c) : d & 6 ? ae(e, t, n, r, i, a, o, s, c) : (d & 64 || d & 128) && l.process(e, t, n, r, i, a, o, s, c, Se);
		}
		u != null && i ? _r(u, e && e.ref, a, t || e, !t) : u == null && e && e.ref != null && _r(e.ref, null, a, e, !0);
	}, y = (e, t, n, r) => {
		if (e == null) o(t.el = u(t.children), n, r);
		else {
			let n = t.el = e.el;
			t.children !== e.children && f(n, t.children);
		}
	}, b = (e, t, n, r) => {
		e == null ? o(t.el = d(t.children || ""), n, r) : t.el = e.el;
	}, x = (e, t, n, r) => {
		[e.el, e.anchor] = _(e.children, t, n, r, e.el, e.anchor);
	}, S = ({ el: e, anchor: t }, n, r) => {
		let i;
		for (; e && e !== t;) i = h(e), o(e, n, r), e = i;
		o(t, n, r);
	}, C = ({ el: e, anchor: t }) => {
		let n;
		for (; e && e !== t;) n = h(e), s(e), e = n;
		s(t);
	}, w = (e, t, n, r, i, a, o, s, c) => {
		if (t.type === "svg" ? o = "svg" : t.type === "math" && (o = "mathml"), e == null) te(t, n, r, i, a, o, s, c);
		else {
			let n = e.el && e.el._isVueCE ? e.el : null;
			try {
				n && n._beginPatch(), ne(e, t, i, a, o, s, c);
			} finally {
				n && n._endPatch();
			}
		}
	}, te = (e, t, n, r, i, a, s, u) => {
		let d, f, { props: m, shapeFlag: h, transition: g, dirs: _ } = e;
		if (d = e.el = l(e.type, a, m && m.is, m), h & 8 ? p(d, e.children) : h & 16 && E(e.children, d, null, r, i, Vi(e, a), s, u), _ && An(e, null, r, "created"), T(d, e, e.scopeId, s, r), m) {
			for (let e in m) e !== "value" && !ee(e) && c(d, e, null, m[e], a, r);
			"value" in m && c(d, "value", null, m.value, a), (f = m.onVnodeBeforeMount) && ya(f, r, e);
		}
		_ && An(e, null, r, "beforeMount");
		let v = Ui(i, g);
		v && g.beforeEnter(d), o(d, t, n), ((f = m && m.onVnodeMounted) || v || _) && Ri(() => {
			try {
				f && ya(f, r, e), v && g.enter(d), _ && An(e, null, r, "mounted");
			} finally {}
		}, i);
	}, T = (e, t, n, r, i) => {
		if (n && g(e, n), r) for (let t = 0; t < r.length; t++) g(e, r[t]);
		if (i) {
			let n = i.subTree;
			if (t === n || Yi(n.type) && (n.ssContent === t || n.ssFallback === t)) {
				let t = i.vnode;
				T(e, t, t.scopeId, t.slotScopeIds, i.parent);
			}
		}
	}, E = (e, t, n, r, i, a, o, s, c = 0) => {
		for (let l = c; l < e.length; l++) {
			let c = e[l] = s ? ga(e[l]) : ha(e[l]);
			v(null, c, t, n, r, i, a, o, s);
		}
	}, ne = (e, n, r, i, a, o, s) => {
		let l = n.el = e.el, { patchFlag: u, dynamicChildren: d, dirs: f } = n;
		u |= e.patchFlag & 16;
		let m = e.props || t, h = n.props || t, g;
		if (r && Hi(r, !1), (g = h.onVnodeBeforeUpdate) && ya(g, r, n, e), f && An(n, e, r, "beforeUpdate"), r && Hi(r, !0), d && (!e.dynamicChildren || e.dynamicChildren.length !== d.length) && (u = 0, s = !1, d = null), (m.innerHTML && h.innerHTML == null || m.textContent && h.textContent == null) && p(l, ""), d ? D(e.dynamicChildren, d, l, r, i, Vi(n, a), o) : s || de(e, n, l, null, r, i, Vi(n, a), o, !1), u > 0) {
			if (u & 16) re(l, m, h, r, a);
			else if (u & 2 && m.class !== h.class && c(l, "class", null, h.class, a), u & 4 && c(l, "style", m.style, h.style, a), u & 8) {
				let e = n.dynamicProps;
				for (let t = 0; t < e.length; t++) {
					let n = e[t], i = m[n], o = h[n];
					(o !== i || n === "value") && c(l, n, i, o, a, r);
				}
			}
			u & 1 && e.children !== n.children && p(l, n.children);
		} else !s && d == null && re(l, m, h, r, a);
		((g = h.onVnodeUpdated) || f) && Ri(() => {
			g && ya(g, r, n, e), f && An(n, e, r, "updated");
		}, i);
	}, D = (e, t, n, r, i, a, o) => {
		for (let s = 0; s < t.length; s++) {
			let c = e[s], l = t[s], u = c.el && (c.type === z || !ca(c, l) || c.shapeFlag & 198) ? m(c.el) : n;
			v(c, l, u, null, r, i, a, o, !0);
		}
	}, re = (e, n, r, i, a) => {
		if (n !== r) {
			if (n !== t) for (let t in n) !ee(t) && !(t in r) && c(e, t, n[t], null, a, i);
			for (let t in r) {
				if (ee(t)) continue;
				let o = r[t], s = n[t];
				o !== s && t !== "value" && c(e, t, s, o, a, i);
			}
			"value" in r && c(e, "value", n.value, r.value, a);
		}
	}, ie = (e, t, n, r, i, a, s, c, l) => {
		let d = t.el = e ? e.el : u(""), f = t.anchor = e ? e.anchor : u(""), { patchFlag: p, dynamicChildren: m, slotScopeIds: h } = t;
		h && (c = c ? c.concat(h) : h), e == null ? (o(d, n, r), o(f, n, r), E(t.children || [], n, f, i, a, s, c, l)) : p > 0 && p & 64 && m && e.dynamicChildren && e.dynamicChildren.length === m.length ? (D(e.dynamicChildren, m, n, i, a, s, c), (t.key != null || i && t === i.subTree) && Wi(e, t, !0)) : de(e, t, n, f, i, a, s, c, l);
	}, ae = (e, t, n, r, i, a, o, s, c) => {
		t.slotScopeIds = s, e == null ? t.shapeFlag & 512 ? i.ctx.activate(t, n, r, o, c) : O(t, n, r, i, a, o, c) : se(e, t, c);
	}, O = (e, t, n, r, i, a, o) => {
		let s = e.component = Sa(e, r, i);
		if (br(e) && (s.ctx.renderer = Se), ja(s, !1, o), s.asyncDep) {
			if (i && i.registerDep(s, ce, o), !e.el) {
				let r = s.subTree = U(Qi);
				b(null, r, t, n), e.placeholder = r.el;
			}
		} else ce(s, e, t, n, i, a, o);
	}, se = (e, t, n) => {
		let r = t.component = e.component;
		if (gi(e, t, n)) if (r.asyncDep && !r.asyncResolved) {
			le(r, t, n);
			return;
		} else r.next = t, r.update();
		else t.el = e.el, r.vnode = t;
	}, ce = (e, t, n, r, i, a, o) => {
		let s = () => {
			if (e.isMounted) {
				let { next: t, bu: n, u: r, parent: s, vnode: c } = e;
				{
					let n = Ki(e);
					if (n) {
						t && (t.el = c.el, le(e, t, o)), n.asyncDep.then(() => {
							Ri(() => {
								e.isUnmounted || l();
							}, i);
						});
						return;
					}
				}
				let u = t, d;
				Hi(e, !1), t ? (t.el = c.el, le(e, t, o)) : t = c, n && oe(n), (d = t.props && t.props.onVnodeBeforeUpdate) && ya(d, s, t, c), Hi(e, !0);
				let f = pi(e), p = e.subTree;
				e.subTree = f, v(p, f, m(p.el), ye(p), e, i, a), t.el = f.el, u === null && yi(e, f.el), r && Ri(r, i), (d = t.props && t.props.onVnodeUpdated) && Ri(() => ya(d, s, t, c), i);
			} else {
				let o, { el: s, props: c } = t, { bm: l, m: u, parent: d, root: f, type: p } = e, m = yr(t);
				if (Hi(e, !1), l && oe(l), !m && (o = c && c.onVnodeBeforeMount) && ya(o, d, t), Hi(e, !0), s && Ce) {
					let t = () => {
						e.subTree = pi(e), Ce(s, e.subTree, e, i, null);
					};
					m && p.__asyncHydrate ? p.__asyncHydrate(s, e, t) : t();
				} else {
					f.ce && f.ce._hasShadowRoot() && f.ce._injectChildStyle(p, e.parent ? e.parent.type : void 0);
					let o = e.subTree = pi(e);
					v(null, o, n, r, e, i, a), t.el = o.el;
				}
				if (u && Ri(u, i), !m && (o = c && c.onVnodeMounted)) {
					let e = t;
					Ri(() => ya(o, d, e), i);
				}
				(t.shapeFlag & 256 || d && yr(d.vnode) && d.vnode.shapeFlag & 256) && e.a && Ri(e.a, i), e.isMounted = !0, t = n = r = null;
			}
		};
		e.scope.on();
		let c = e.effect = new Oe(s);
		e.scope.off();
		let l = e.update = c.run.bind(c), u = e.job = c.runIfDirty.bind(c);
		u.i = e, u.id = e.uid, c.scheduler = () => yn(u), Hi(e, !0), l();
	}, le = (e, t, n) => {
		t.component = e;
		let r = e.vnode.props;
		e.vnode = t, e.next = null, wi(e, t.props, r, n), Li(e, t.children, n), Ue(), Sn(e), We();
	}, de = (e, t, n, r, i, a, o, s, c = !1) => {
		let l = e && e.children, u = e ? e.shapeFlag : 0, d = t.children, { patchFlag: f, shapeFlag: m } = t;
		if (f > 0) {
			if (f & 128) {
				pe(l, d, n, r, i, a, o, s, c);
				return;
			}
			if (f & 256) {
				fe(l, d, n, r, i, a, o, s, c);
				return;
			}
		}
		m & 8 ? (u & 16 && ve(l, i, a), d !== l && p(n, d)) : u & 16 ? m & 16 ? pe(l, d, n, r, i, a, o, s, c) : ve(l, i, a, !0) : (u & 8 && p(n, ""), m & 16 && E(d, n, r, i, a, o, s, c));
	}, fe = (e, t, r, i, a, o, s, c, l) => {
		e ||= n, t ||= n;
		let u = e.length, d = t.length, f = Math.min(u, d), p;
		for (p = 0; p < f; p++) {
			let n = t[p] = l ? ga(t[p]) : ha(t[p]);
			v(e[p], n, r, null, a, o, s, c, l);
		}
		u > d ? ve(e, a, o, !0, !1, f) : E(t, r, i, a, o, s, c, l, f);
	}, pe = (e, t, r, i, a, o, s, c, l) => {
		let u = 0, d = t.length, f = e.length - 1, p = d - 1;
		for (; u <= f && u <= p;) {
			let n = e[u], i = t[u] = l ? ga(t[u]) : ha(t[u]);
			if (ca(n, i)) v(n, i, r, null, a, o, s, c, l);
			else break;
			u++;
		}
		for (; u <= f && u <= p;) {
			let n = e[f], i = t[p] = l ? ga(t[p]) : ha(t[p]);
			if (ca(n, i)) v(n, i, r, null, a, o, s, c, l);
			else break;
			f--, p--;
		}
		if (u > f) {
			if (u <= p) {
				let e = p + 1, n = e < d ? t[e].el : i;
				for (; u <= p;) v(null, t[u] = l ? ga(t[u]) : ha(t[u]), r, n, a, o, s, c, l), u++;
			}
		} else if (u > p) for (; u <= f;) he(e[u], a, o, !0), u++;
		else {
			let m = u, h = u, g = /* @__PURE__ */ new Map();
			for (u = h; u <= p; u++) {
				let e = t[u] = l ? ga(t[u]) : ha(t[u]);
				e.key != null && g.set(e.key, u);
			}
			let _, y = 0, b = p - h + 1, x = !1, S = 0, C = Array(b);
			for (u = 0; u < b; u++) C[u] = 0;
			for (u = m; u <= f; u++) {
				let n = e[u];
				if (y >= b) {
					he(n, a, o, !0);
					continue;
				}
				let i;
				if (n.key != null) i = g.get(n.key);
				else for (_ = h; _ <= p; _++) if (C[_ - h] === 0 && ca(n, t[_])) {
					i = _;
					break;
				}
				i === void 0 ? he(n, a, o, !0) : (C[i - h] = u + 1, i >= S ? S = i : x = !0, v(n, t[i], r, null, a, o, s, c, l), y++);
			}
			let w = x ? Gi(C) : n;
			for (_ = w.length - 1, u = b - 1; u >= 0; u--) {
				let e = h + u, n = t[e], f = t[e + 1], p = e + 1 < d ? f.el || Ji(f) : i;
				C[u] === 0 ? v(null, n, r, p, a, o, s, c, l) : x && (_ < 0 || u !== w[_] ? me(n, r, p, 2) : _--);
			}
		}
	}, me = (e, t, n, r, i = null) => {
		let { el: a, type: c, transition: l, children: u, shapeFlag: d } = e;
		if (d & 6) {
			me(e.component.subTree, t, n, r);
			return;
		}
		if (d & 128) {
			e.suspense.move(t, n, r);
			return;
		}
		if (d & 64) {
			c.move(e, t, n, Se);
			return;
		}
		if (c === z) {
			o(a, t, n);
			for (let e = 0; e < u.length; e++) me(u[e], t, n, r);
			o(e.anchor, t, n);
			return;
		}
		if (c === $i) {
			S(e, t, n);
			return;
		}
		if (r !== 2 && d & 1 && l) if (r === 0) l.persisted && !a[Qn] ? o(a, t, n) : (l.beforeEnter(a), o(a, t, n), Ri(() => l.enter(a), i));
		else {
			let { leave: r, delayLeave: i, afterLeave: c } = l, u = () => {
				e.ctx.isUnmounted ? s(a) : o(a, t, n);
			}, d = () => {
				let e = a._isLeaving || !!a[Qn];
				a._isLeaving && a[Qn](!0), l.persisted && !e ? u() : r(a, () => {
					u(), c && c();
				});
			};
			i ? i(a, u, d) : d();
		}
		else o(a, t, n);
	}, he = (e, t, n, r = !1, i = !1) => {
		let { type: a, props: o, ref: s, children: c, dynamicChildren: l, shapeFlag: u, patchFlag: d, dirs: f, cacheIndex: p, memo: m } = e;
		if (d === -2 && (i = !1), s != null && (Ue(), _r(s, null, n, e, !0), We()), p != null && (t.renderCache[p] = void 0), u & 256) {
			t.ctx.deactivate(e);
			return;
		}
		let h = u & 1 && f, g = !yr(e), _;
		if (g && (_ = o && o.onVnodeBeforeUnmount) && ya(_, t, e), u & 6) _e(e.component, n, r);
		else {
			if (u & 128) {
				e.suspense.unmount(n, r);
				return;
			}
			h && An(e, null, t, "beforeUnmount"), u & 64 ? e.type.remove(e, t, n, Se, r) : l && !l.hasOnce && (a !== z || d > 0 && d & 64) ? ve(l, t, n, !1, !0) : (a === z && d & 384 || !i && u & 16) && ve(c, t, n), r && k(e);
		}
		let v = m != null && p == null;
		(g && (_ = o && o.onVnodeUnmounted) || h || v) && Ri(() => {
			_ && ya(_, t, e), h && An(e, null, t, "unmounted"), v && (e.el = null);
		}, n);
	}, k = (e) => {
		let { type: t, el: n, anchor: r, transition: i } = e;
		if (t === z) {
			ge(n, r);
			return;
		}
		if (t === $i) {
			C(e);
			return;
		}
		let a = () => {
			s(n), i && !i.persisted && i.afterLeave && i.afterLeave();
		};
		if (e.shapeFlag & 1 && i && !i.persisted) {
			let { leave: t, delayLeave: r } = i, o = () => t(n, a);
			r ? r(e.el, a, o) : o();
		} else a();
	}, ge = (e, t) => {
		let n;
		for (; e !== t;) n = h(e), s(e), e = n;
		s(t);
	}, _e = (e, t, n) => {
		let { bum: r, scope: i, job: a, subTree: o, um: s, m: c, a: l } = e;
		qi(c), qi(l), r && oe(r), i.stop(), a && (a.flags |= 8, he(o, e, t, n)), s && Ri(s, t), Ri(() => {
			e.isUnmounted = !0;
		}, t);
	}, ve = (e, t, n, r = !1, i = !1, a = 0) => {
		for (let o = a; o < e.length; o++) he(e[o], t, n, r, i);
	}, ye = (e) => {
		if (e.shapeFlag & 6) return ye(e.component.subTree);
		if (e.shapeFlag & 128) return e.suspense.next();
		let t = h(e.anchor || e.el), n = t && t[zn];
		return n ? h(n) : t;
	}, be = !1, xe = (e, t, n) => {
		let r;
		e == null ? t._vnode && (he(t._vnode, null, null, !0), r = t._vnode.component) : v(t._vnode || null, e, t, null, null, null, n), t._vnode = e, be ||= (be = !0, Sn(r), Cn(), !1);
	}, Se = {
		p: v,
		um: he,
		m: me,
		r: k,
		mt: O,
		mc: E,
		pc: de,
		pbc: D,
		n: ye,
		o: e
	}, A, Ce;
	return i && ([A, Ce] = i(Se)), {
		render: xe,
		hydrate: A,
		createApp: oi(xe, A)
	};
}
function Vi({ type: e, props: t }, n) {
	return n === "svg" && e === "foreignObject" || n === "mathml" && e === "annotation-xml" && t && t.encoding && t.encoding.includes("html") ? void 0 : n;
}
function Hi({ effect: e, job: t }, n) {
	n ? (e.flags |= 32, t.flags |= 4) : (e.flags &= -33, t.flags &= -5);
}
function Ui(e, t) {
	return (!e || e && !e.pendingBranch) && t && !t.persisted;
}
function Wi(e, t, n = !1) {
	let r = e.children, i = t.children;
	if (d(r) && d(i)) for (let e = 0; e < r.length; e++) {
		let t = r[e], a = i[e];
		a.shapeFlag & 1 && !a.dynamicChildren && ((a.patchFlag <= 0 || a.patchFlag === 32) && (a = i[e] = ga(i[e]), a.el = t.el), !n && a.patchFlag !== -2 && Wi(t, a)), a.type === Zi && (a.patchFlag === -1 && (a = i[e] = ga(a)), a.el = t.el), a.type === Qi && !a.el && (a.el = t.el);
	}
}
function Gi(e) {
	let t = e.slice(), n = [0], r, i, a, o, s, c = e.length;
	for (r = 0; r < c; r++) {
		let c = e[r];
		if (c !== 0) {
			if (i = n[n.length - 1], e[i] < c) {
				t[r] = i, n.push(r);
				continue;
			}
			for (a = 0, o = n.length - 1; a < o;) s = a + o >> 1, e[n[s]] < c ? a = s + 1 : o = s;
			c < e[n[a]] && (a > 0 && (t[r] = n[a - 1]), n[a] = r);
		}
	}
	for (a = n.length, o = n[a - 1]; a-- > 0;) n[a] = o, o = t[o];
	return n;
}
function Ki(e) {
	let t = e.subTree.component;
	if (t) return t.asyncDep && !t.asyncResolved ? t : Ki(t);
}
function qi(e) {
	if (e) for (let t = 0; t < e.length; t++) e[t].flags |= 8;
}
function Ji(e) {
	if (e.placeholder) return e.placeholder;
	let t = e.component;
	return t ? Ji(t.subTree) : null;
}
var Yi = (e) => e.__isSuspense;
function Xi(e, t) {
	t && t.pendingBranch ? d(e) ? t.effects.push(...e) : t.effects.push(e) : xn(e);
}
var z = /* @__PURE__ */ Symbol.for("v-fgt"), Zi = /* @__PURE__ */ Symbol.for("v-txt"), Qi = /* @__PURE__ */ Symbol.for("v-cmt"), $i = /* @__PURE__ */ Symbol.for("v-stc"), ea = [], ta = null;
function B(e = !1) {
	ea.push(ta = e ? null : []);
}
function na() {
	ea.pop(), ta = ea[ea.length - 1] || null;
}
var ra = 1;
function ia(e, t = !1) {
	ra += e, e < 0 && ta && t && (ta.hasOnce = !0);
}
function aa(e) {
	return e.dynamicChildren = ra > 0 ? ta || n : null, na(), ra > 0 && ta && ta.push(e), e;
}
function V(e, t, n, r, i, a) {
	return aa(H(e, t, n, r, i, a, !0));
}
function oa(e, t, n, r, i) {
	return aa(U(e, t, n, r, i, !0));
}
function sa(e) {
	return e ? e.__v_isVNode === !0 : !1;
}
function ca(e, t) {
	return e.type === t.type && e.key === t.key;
}
var la = ({ key: e }) => e ?? null, ua = ({ ref: e, ref_key: t, ref_for: n }) => (typeof e == "number" && (e = "" + e), e == null ? null : g(e) || /* @__PURE__ */ Kt(e) || h(e) ? {
	i: En,
	r: e,
	k: t,
	f: !!n
} : e);
function H(e, t = null, n = null, r = 0, i = null, a = e === z ? 0 : 1, o = !1, s = !1) {
	let c = {
		__v_isVNode: !0,
		__v_skip: !0,
		type: e,
		props: t,
		key: t && la(t),
		ref: t && ua(t),
		scopeId: Dn,
		slotScopeIds: null,
		children: n,
		component: null,
		suspense: null,
		ssContent: null,
		ssFallback: null,
		dirs: null,
		transition: null,
		el: null,
		anchor: null,
		target: null,
		targetStart: null,
		targetAnchor: null,
		staticCount: 0,
		shapeFlag: a,
		patchFlag: r,
		dynamicProps: i,
		dynamicChildren: null,
		appContext: null,
		ctx: En
	};
	return s ? (_a(c, n), a & 128 && e.normalize(c)) : n && (c.shapeFlag |= g(n) ? 8 : 16), ra > 0 && !o && ta && (c.patchFlag > 0 || a & 6) && c.patchFlag !== 32 && ta.push(c), c;
}
var U = da;
function da(e, t = null, n = null, r = 0, i = null, a = !1) {
	if ((!e || e === Lr) && (e = Qi), sa(e)) {
		let r = pa(e, t, !0);
		return n && _a(r, n), ra > 0 && !a && ta && (r.shapeFlag & 6 ? ta[ta.indexOf(e)] = r : ta.push(r)), r.patchFlag = -2, r;
	}
	if (Ba(e) && (e = e.__vccOpts), t) {
		t = fa(t);
		let { class: e, style: n } = t;
		e && !g(e) && (t.class = k(e)), v(n) && (/* @__PURE__ */ Ht(n) && !d(n) && (n = s({}, n)), t.style = de(n));
	}
	let o = g(e) ? 1 : Yi(e) ? 128 : Bn(e) ? 64 : v(e) ? 4 : h(e) ? 2 : 0;
	return H(e, t, n, r, i, o, a, !0);
}
function fa(e) {
	return e ? /* @__PURE__ */ Ht(e) || Si(e) ? s({}, e) : e : null;
}
function pa(e, t, n = !1, r = !1) {
	let { props: i, ref: a, patchFlag: o, children: s, transition: c } = e, l = t ? va(i || {}, t) : i, u = {
		__v_isVNode: !0,
		__v_skip: !0,
		type: e.type,
		props: l,
		key: l && la(l),
		ref: t && t.ref ? n && a ? d(a) ? a.concat(ua(t)) : [a, ua(t)] : ua(t) : a,
		scopeId: e.scopeId,
		slotScopeIds: e.slotScopeIds,
		children: s,
		target: e.target,
		targetStart: e.targetStart,
		targetAnchor: e.targetAnchor,
		staticCount: e.staticCount,
		shapeFlag: e.shapeFlag,
		patchFlag: t && e.type !== z ? o === -1 ? 16 : o | 16 : o,
		dynamicProps: e.dynamicProps,
		dynamicChildren: e.dynamicChildren,
		appContext: e.appContext,
		dirs: e.dirs,
		transition: c,
		component: e.component,
		suspense: e.suspense,
		ssContent: e.ssContent && pa(e.ssContent),
		ssFallback: e.ssFallback && pa(e.ssFallback),
		placeholder: e.placeholder,
		el: e.el,
		anchor: e.anchor,
		ctx: e.ctx,
		ce: e.ce
	};
	return c && r && dr(u, c.clone(u)), u;
}
function W(e = " ", t = 0) {
	return U(Zi, null, e, t);
}
function ma(e, t) {
	let n = U($i, null, e);
	return n.staticCount = t, n;
}
function G(e = "", t = !1) {
	return t ? (B(), oa(Qi, null, e)) : U(Qi, null, e);
}
function ha(e) {
	return e == null || typeof e == "boolean" ? U(Qi) : d(e) ? U(z, null, e.slice()) : sa(e) ? ga(e) : U(Zi, null, String(e));
}
function ga(e) {
	return e.el === null && e.patchFlag !== -1 || e.memo ? e : pa(e);
}
function _a(e, t) {
	let n = 0, { shapeFlag: r } = e;
	if (t == null) t = null;
	else if (d(t)) n = 16;
	else if (typeof t == "object") if (r & 65) {
		let n = t.default;
		n && (n._c && (n._d = !1), _a(e, n()), n._c && (n._d = !0));
		return;
	} else {
		n = 32;
		let r = t._;
		!r && !Si(t) ? t._ctx = En : r === 3 && En && (En.slots._ === 1 ? t._ = 1 : (t._ = 2, e.patchFlag |= 1024));
	}
	else if (h(t)) {
		if (r & 65) {
			_a(e, { default: t });
			return;
		}
		t = {
			default: t,
			_ctx: En
		}, n = 32;
	} else t = String(t), r & 64 ? (n = 16, t = [W(t)]) : n = 8;
	e.children = t, e.shapeFlag |= n;
}
function va(...e) {
	let t = {};
	for (let n = 0; n < e.length; n++) {
		let r = e[n];
		for (let e in r) if (e === "class") t.class !== r.class && (t.class = k([t.class, r.class]));
		else if (e === "style") t.style = de([t.style, r.style]);
		else if (a(e)) {
			let n = t[e], i = r[e];
			i && n !== i && !(d(n) && n.includes(i)) ? t[e] = n ? [].concat(n, i) : i : i == null && n == null && !o(e) && (t[e] = i);
		} else e !== "" && (t[e] = r[e]);
	}
	return t;
}
function ya(e, t, n, r = null) {
	sn(e, t, 7, [n, r]);
}
var ba = ii(), xa = 0;
function Sa(e, n, r) {
	let i = e.type, a = (n ? n.appContext : e.appContext) || ba, o = {
		uid: xa++,
		vnode: e,
		type: i,
		parent: n,
		appContext: a,
		root: null,
		next: null,
		subTree: null,
		effect: null,
		update: null,
		job: null,
		scope: new Te(!0),
		render: null,
		proxy: null,
		exposed: null,
		exposeProxy: null,
		withProxy: null,
		provides: n ? n.provides : Object.create(a.provides),
		ids: n ? n.ids : [
			"",
			0,
			0
		],
		accessCache: null,
		renderCache: [],
		components: null,
		directives: null,
		propsOptions: Oi(i, a),
		emitsOptions: di(i, a),
		emit: null,
		emitted: null,
		propsDefaults: t,
		inheritAttrs: i.inheritAttrs,
		ctx: t,
		data: t,
		props: t,
		attrs: t,
		slots: t,
		refs: t,
		setupState: t,
		setupContext: null,
		suspense: r,
		suspenseId: r ? r.pendingId : 0,
		asyncDep: null,
		asyncResolved: !1,
		isMounted: !1,
		isUnmounted: !1,
		isDeactivated: !1,
		bc: null,
		c: null,
		bm: null,
		m: null,
		bu: null,
		u: null,
		um: null,
		bum: null,
		da: null,
		a: null,
		rtg: null,
		rtc: null,
		ec: null,
		sp: null
	};
	return o.ctx = { _: o }, o.root = n ? n.root : o, o.emit = li.bind(null, o), e.ce && e.ce(o), o;
}
var Ca = null, wa = () => Ca || En, Ta, Ea;
{
	let e = ue(), t = (t, n) => {
		let r;
		return (r = e[t]) || (r = e[t] = []), r.push(n), (e) => {
			r.length > 1 ? r.forEach((t) => t(e)) : r[0](e);
		};
	};
	Ta = t("__VUE_INSTANCE_SETTERS__", (e) => Ca = e), Ea = t("__VUE_SSR_SETTERS__", (e) => Aa = e);
}
var Da = (e) => {
	let t = Ca;
	return Ta(e), e.scope.on(), () => {
		e.scope.off(), Ta(t);
	};
}, Oa = () => {
	Ca && Ca.scope.off(), Ta(null);
};
function ka(e) {
	return e.vnode.shapeFlag & 4;
}
var Aa = !1;
function ja(e, t = !1, n = !1) {
	t && Ea(t);
	let { props: r, children: i } = e.vnode, a = ka(e);
	Ci(e, r, a, t), Ii(e, i, n || t);
	let o = a ? Ma(e, t) : void 0;
	return t && Ea(!1), o;
}
function Ma(e, t) {
	let n = e.type;
	e.accessCache = /* @__PURE__ */ Object.create(null), e.proxy = new Proxy(e.ctx, Vr);
	let { setup: r } = n;
	if (r) {
		Ue();
		let n = e.setupContext = r.length > 1 ? Ra(e) : null, i = Da(e), a = on(r, e, 0, [e.props, n]), o = y(a);
		if (We(), i(), (o || e.sp) && !yr(e) && mr(e), o) {
			if (a.then(Oa, Oa), t) return a.then((n) => {
				Na(e, n, t);
			}).catch((t) => {
				cn(t, e, 0);
			});
			e.asyncDep = a;
		} else Na(e, a, t);
	} else Ia(e, t);
}
function Na(e, t, n) {
	h(t) ? e.type.__ssrInlineRender ? e.ssrRender = t : e.render = t : v(t) && (e.setupState = Xt(t)), Ia(e, n);
}
var Pa, Fa;
function Ia(e, t, n) {
	let i = e.type;
	if (!e.render) {
		if (!t && Pa && !i.render) {
			let t = i.template || Jr(e).template;
			if (t) {
				let { isCustomElement: n, compilerOptions: r } = e.appContext.config, { delimiters: a, compilerOptions: o } = i;
				i.render = Pa(t, s(s({
					isCustomElement: n,
					delimiters: a
				}, r), o));
			}
		}
		e.render = i.render || r, Fa && Fa(e);
	}
	{
		let t = Da(e);
		Ue();
		try {
			Wr(e);
		} finally {
			We(), t();
		}
	}
}
var La = { get(e, t) {
	return et(e, "get", ""), e[t];
} };
function Ra(e) {
	return {
		attrs: new Proxy(e.attrs, La),
		slots: e.slots,
		emit: e.emit,
		expose: (t) => {
			e.exposed = t || {};
		}
	};
}
function za(e) {
	return e.exposed ? e.exposeProxy ||= new Proxy(Xt(Ut(e.exposed)), {
		get(t, n) {
			if (n in t) return t[n];
			if (n in zr) return zr[n](e);
		},
		has(e, t) {
			return t in e || t in zr;
		}
	}) : e.proxy;
}
function Ba(e) {
	return h(e) && "__vccOpts" in e;
}
var K = (e, t) => /* @__PURE__ */ Qt(e, t, Aa);
function Va(e, t, n) {
	try {
		ia(-1);
		let r = arguments.length;
		return r === 2 ? v(t) && !d(t) ? sa(t) ? U(e, null, [t]) : U(e, t) : U(e, null, t) : (r > 3 ? n = Array.prototype.slice.call(arguments, 2) : r === 3 && sa(n) && (n = [n]), U(e, t, n));
	} finally {
		ia(1);
	}
}
var Ha = "3.5.40", Ua = void 0, Wa = typeof window < "u" && window.trustedTypes;
if (Wa) try {
	Ua = /* @__PURE__ */ Wa.createPolicy("vue", { createHTML: (e) => e });
} catch {}
var Ga = Ua ? (e) => Ua.createHTML(e) : (e) => e, Ka = "http://www.w3.org/2000/svg", qa = "http://www.w3.org/1998/Math/MathML", Ja = typeof document < "u" ? document : null, Ya = Ja && /* @__PURE__ */ Ja.createElement("template"), Xa = {
	insert: (e, t, n) => {
		t.insertBefore(e, n || null);
	},
	remove: (e) => {
		let t = e.parentNode;
		t && t.removeChild(e);
	},
	createElement: (e, t, n, r) => {
		let i = t === "svg" ? Ja.createElementNS(Ka, e) : t === "mathml" ? Ja.createElementNS(qa, e) : n ? Ja.createElement(e, { is: n }) : Ja.createElement(e);
		return e === "select" && r && r.multiple != null && i.setAttribute("multiple", r.multiple), i;
	},
	createText: (e) => Ja.createTextNode(e),
	createComment: (e) => Ja.createComment(e),
	setText: (e, t) => {
		e.nodeValue = t;
	},
	setElementText: (e, t) => {
		e.textContent = t;
	},
	parentNode: (e) => e.parentNode,
	nextSibling: (e) => e.nextSibling,
	querySelector: (e) => Ja.querySelector(e),
	setScopeId(e, t) {
		e.setAttribute(t, "");
	},
	insertStaticContent(e, t, n, r, i, a) {
		let o = n ? n.previousSibling : t.lastChild;
		if (i && (i === a || i.nextSibling)) for (; t.insertBefore(i.cloneNode(!0), n), !(i === a || !(i = i.nextSibling)););
		else {
			Ya.innerHTML = Ga(r === "svg" ? `<svg>${e}</svg>` : r === "mathml" ? `<math>${e}</math>` : e);
			let i = Ya.content;
			if (r === "svg" || r === "mathml") {
				let e = i.firstChild;
				for (; e.firstChild;) i.appendChild(e.firstChild);
				i.removeChild(e);
			}
			t.insertBefore(i, n);
		}
		return [o ? o.nextSibling : t.firstChild, n ? n.previousSibling : t.lastChild];
	}
}, Za = "transition", Qa = "animation", $a = /* @__PURE__ */ Symbol("_vtc"), eo = {
	name: String,
	type: String,
	css: {
		type: Boolean,
		default: !0
	},
	duration: [
		String,
		Number,
		Object
	],
	enterFromClass: String,
	enterActiveClass: String,
	enterToClass: String,
	appearFromClass: String,
	appearActiveClass: String,
	appearToClass: String,
	leaveFromClass: String,
	leaveActiveClass: String,
	leaveToClass: String
}, to = /* @__PURE__ */ s({}, nr, eo), no = /* @__PURE__ */ ((e) => (e.displayName = "Transition", e.props = to, e))((e, { slots: t }) => Va(or, ao(e), t)), ro = (e, t = []) => {
	d(e) ? e.forEach((e) => e(...t)) : e && e(...t);
}, io = (e) => e ? d(e) ? e.some((e) => e.length > 1) : e.length > 1 : !1;
function ao(e) {
	let t = {};
	for (let n in e) n in eo || (t[n] = e[n]);
	if (e.css === !1) return t;
	let { name: n = "v", type: r, duration: i, enterFromClass: a = `${n}-enter-from`, enterActiveClass: o = `${n}-enter-active`, enterToClass: c = `${n}-enter-to`, appearFromClass: l = a, appearActiveClass: u = o, appearToClass: d = c, leaveFromClass: f = `${n}-leave-from`, leaveActiveClass: p = `${n}-leave-active`, leaveToClass: m = `${n}-leave-to` } = e, h = oo(i), g = h && h[0], _ = h && h[1], { onBeforeEnter: v, onEnter: y, onEnterCancelled: b, onLeave: x, onLeaveCancelled: S, onBeforeAppear: C = v, onAppear: w = y, onAppearCancelled: ee = b } = t, te = (e, t, n, r) => {
		e._enterCancelled = r, lo(e, t ? d : c), lo(e, t ? u : o), n && n();
	}, T = (e, t) => {
		e._isLeaving = !1, lo(e, f), lo(e, m), lo(e, p), t && t();
	}, E = (e) => (t, n) => {
		let i = e ? w : y, o = () => te(t, e, n);
		ro(i, [t, o]), uo(() => {
			lo(t, e ? l : a), co(t, e ? d : c), io(i) || po(t, r, g, o);
		});
	};
	return s(t, {
		onBeforeEnter(e) {
			ro(v, [e]), co(e, a), co(e, o);
		},
		onBeforeAppear(e) {
			ro(C, [e]), co(e, l), co(e, u);
		},
		onEnter: E(!1),
		onAppear: E(!0),
		onLeave(e, t) {
			e._isLeaving = !0;
			let n = () => T(e, t);
			co(e, f), e._enterCancelled ? (co(e, p), _o(e)) : (_o(e), co(e, p)), uo(() => {
				e._isLeaving && (lo(e, f), co(e, m), io(x) || po(e, r, _, n));
			}), ro(x, [e, n]);
		},
		onEnterCancelled(e) {
			te(e, !1, void 0, !0), ro(b, [e]);
		},
		onAppearCancelled(e) {
			te(e, !0, void 0, !0), ro(ee, [e]);
		},
		onLeaveCancelled(e) {
			T(e), ro(S, [e]);
		}
	});
}
function oo(e) {
	if (e == null) return null;
	if (v(e)) return [so(e.enter), so(e.leave)];
	{
		let t = so(e);
		return [t, t];
	}
}
function so(e) {
	return ce(e);
}
function co(e, t) {
	t.split(/\s+/).forEach((t) => t && e.classList.add(t)), (e[$a] || (e[$a] = /* @__PURE__ */ new Set())).add(t);
}
function lo(e, t) {
	t.split(/\s+/).forEach((t) => t && e.classList.remove(t));
	let n = e[$a];
	n && (n.delete(t), n.size || (e[$a] = void 0));
}
function uo(e) {
	requestAnimationFrame(() => {
		requestAnimationFrame(e);
	});
}
var fo = 0;
function po(e, t, n, r) {
	let i = e._endId = ++fo, a = () => {
		i === e._endId && r();
	};
	if (n != null) return setTimeout(a, n);
	let { type: o, timeout: s, propCount: c } = mo(e, t);
	if (!o) return r();
	let l = o + "end", u = 0, d = () => {
		e.removeEventListener(l, f), a();
	}, f = (t) => {
		t.target === e && ++u >= c && d();
	};
	setTimeout(() => {
		u < c && d();
	}, s + 1), e.addEventListener(l, f);
}
function mo(e, t) {
	let n = window.getComputedStyle(e), r = (e) => (n[e] || "").split(", "), i = r(`${Za}Delay`), a = r(`${Za}Duration`), o = ho(i, a), s = r(`${Qa}Delay`), c = r(`${Qa}Duration`), l = ho(s, c), u = null, d = 0, f = 0;
	t === Za ? o > 0 && (u = Za, d = o, f = a.length) : t === Qa ? l > 0 && (u = Qa, d = l, f = c.length) : (d = Math.max(o, l), u = d > 0 ? o > l ? Za : Qa : null, f = u ? u === Za ? a.length : c.length : 0);
	let p = u === Za && /\b(?:transform|all)(?:,|$)/.test(r(`${Za}Property`).toString());
	return {
		type: u,
		timeout: d,
		propCount: f,
		hasTransform: p
	};
}
function ho(e, t) {
	for (; e.length < t.length;) e = e.concat(e);
	return Math.max(...t.map((t, n) => go(t) + go(e[n])));
}
function go(e) {
	return e === "auto" ? 0 : Number(e.slice(0, -1).replace(",", ".")) * 1e3;
}
function _o(e) {
	return (e ? e.ownerDocument : document).body.offsetHeight;
}
function vo(e, t, n) {
	let r = e[$a];
	r && (t = (t ? [t, ...r] : [...r]).join(" ")), t == null ? e.removeAttribute("class") : n ? e.setAttribute("class", t) : e.className = t;
}
var yo = /* @__PURE__ */ Symbol("_vod"), bo = /* @__PURE__ */ Symbol("_vsh"), xo = /* @__PURE__ */ Symbol(""), So = /(?:^|;)\s*display\s*:/;
function Co(e, t, n) {
	let r = e.style, i = g(n), a = !1;
	if (n && !i) {
		if (t) if (g(t)) for (let e of t.split(";")) {
			let t = e.slice(0, e.indexOf(":")).trim();
			n[t] ?? To(r, t, "");
		}
		else for (let e in t) n[e] ?? To(r, e, "");
		for (let i in n) {
			i === "display" && (a = !0);
			let o = n[i];
			o == null ? To(r, i, "") : ko(e, i, !g(t) && t ? t[i] : void 0, o) || To(r, i, o);
		}
	} else if (i) {
		if (t !== n) {
			let e = r[xo];
			e && (n += ";" + e), r.cssText = n, a = So.test(n);
		}
	} else t && e.removeAttribute("style");
	yo in e && (e[yo] = a ? r.display : "", e[bo] && (r.display = "none"));
}
var wo = /\s*!important$/;
function To(e, t, n) {
	if (d(n)) n.forEach((n) => To(e, t, n));
	else if (n ??= "", t.startsWith("--")) e.setProperty(t, n);
	else {
		let r = Oo(e, t);
		wo.test(n) ? e.setProperty(D(r), n.replace(wo, ""), "important") : e[r] = n;
	}
}
var Eo = [
	"Webkit",
	"Moz",
	"ms"
], Do = {};
function Oo(e, t) {
	let n = Do[t];
	if (n) return n;
	let r = E(t);
	if (r !== "filter" && r in e) return Do[t] = r;
	r = re(r);
	for (let n = 0; n < Eo.length; n++) {
		let i = Eo[n] + r;
		if (i in e) return Do[t] = i;
	}
	return t;
}
function ko(e, t, n, r) {
	return e.tagName === "TEXTAREA" && (t === "width" || t === "height") && g(r) && n === r;
}
var Ao = "http://www.w3.org/1999/xlink";
function jo(e, t, n, r, i, a = _e(t)) {
	r && t.startsWith("xlink:") ? n == null ? e.removeAttributeNS(Ao, t.slice(6, t.length)) : e.setAttributeNS(Ao, t, n) : n == null || a && !ve(n) ? e.removeAttribute(t) : e.setAttribute(t, a ? "" : _(n) ? String(n) : n);
}
function Mo(e, t, n, r, i) {
	if (t === "innerHTML" || t === "textContent") {
		n != null && (e[t] = t === "innerHTML" ? Ga(n) : n);
		return;
	}
	let a = e.tagName;
	if (t === "value" && a !== "PROGRESS" && !a.includes("-")) {
		let r = a === "OPTION" ? e.getAttribute("value") || "" : e.value, i = n == null ? e.type === "checkbox" ? "on" : "" : String(n);
		(r !== i || !("_value" in e)) && (e.value = i), n ?? e.removeAttribute(t), e._value = n;
		return;
	}
	let o = !1;
	if (n === "" || n == null) {
		let r = typeof e[t];
		r === "boolean" ? n = ve(n) : n == null && r === "string" ? (n = "", o = !0) : r === "number" && (n = 0, o = !0);
	}
	try {
		e[t] = n;
	} catch {}
	o && e.removeAttribute(i || t);
}
function No(e, t, n, r) {
	e.addEventListener(t, n, r);
}
function Po(e, t, n, r) {
	e.removeEventListener(t, n, r);
}
var Fo = /* @__PURE__ */ Symbol("_vei");
function Io(e, t, n, r, i = null) {
	let a = e[Fo] || (e[Fo] = {}), o = a[t];
	if (r && o) o.value = r;
	else {
		let [n, s] = zo(t);
		r ? No(e, n, a[t] = Uo(r, i), s) : o && (Po(e, n, o, s), a[t] = void 0);
	}
}
var Lo = /(Once|Passive|Capture)$/, Ro = /^on:?(?:Once|Passive|Capture)$/;
function zo(e) {
	let t, n;
	for (; (n = e.match(Lo)) && !Ro.test(e);) t ||= {}, e = e.slice(0, e.length - n[1].length), t[n[1].toLowerCase()] = !0;
	return [e[2] === ":" ? e.slice(3) : D(e.slice(2)), t];
}
var Bo = 0, Vo = /* @__PURE__ */ Promise.resolve(), Ho = () => Bo ||= (Vo.then(() => Bo = 0), Date.now());
function Uo(e, t) {
	let n = (e) => {
		if (!e._vts) e._vts = Date.now();
		else if (e._vts <= n.attached) return;
		let r = n.value;
		if (d(r)) {
			let n = e.stopImmediatePropagation;
			e.stopImmediatePropagation = () => {
				n.call(e), e._stopped = !0;
			};
			let i = r.slice(), a = [e];
			for (let n = 0; n < i.length && !e._stopped; n++) {
				let e = i[n];
				e && sn(e, t, 5, a);
			}
		} else sn(r, t, 5, [e]);
	};
	return n.value = e, n.attached = Ho(), n;
}
var Wo = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && e.charCodeAt(2) > 96 && e.charCodeAt(2) < 123, Go = (e, t, n, r, i, s) => {
	let c = i === "svg";
	t === "class" ? vo(e, r, c) : t === "style" ? Co(e, n, r) : a(t) ? o(t) || Io(e, t, n, r, s) : (t[0] === "." ? (t = t.slice(1), !0) : t[0] === "^" ? (t = t.slice(1), !1) : Ko(e, t, r, c)) ? (Mo(e, t, r), !e.tagName.includes("-") && (t === "value" || t === "checked" || t === "selected") && jo(e, t, r, c, s, t !== "value")) : e._isVueCE && (qo(e, t) || e._def.__asyncLoader && (/[A-Z]/.test(t) || !g(r))) ? Mo(e, E(t), r, s, t) : (t === "true-value" ? e._trueValue = r : t === "false-value" && (e._falseValue = r), jo(e, t, r, c));
};
function Ko(e, t, n, r) {
	if (r) return !!(t === "innerHTML" || t === "textContent" || t in e && Wo(t) && h(n));
	if (t === "spellcheck" || t === "draggable" || t === "translate" || t === "autocorrect" || t === "sandbox" && e.tagName === "IFRAME" || t === "form" || t === "list" && e.tagName === "INPUT" || t === "type" && e.tagName === "TEXTAREA") return !1;
	if (t === "width" || t === "height") {
		let t = e.tagName;
		if (t === "IMG" || t === "VIDEO" || t === "CANVAS" || t === "SOURCE") return !1;
	}
	return Wo(t) && g(n) ? !1 : t in e;
}
function qo(e, t) {
	let n = e._def.props;
	if (!n) return !1;
	let r = E(t);
	return Array.isArray(n) ? n.some((e) => E(e) === r) : Object.keys(n).some((e) => E(e) === r);
}
var Jo = (e) => {
	let t = e.props["onUpdate:modelValue"] || !1;
	return d(t) ? (e) => oe(t, e) : t;
};
function Yo(e) {
	e.target.composing = !0;
}
function Xo(e) {
	let t = e.target;
	t.composing && (t.composing = !1, t.dispatchEvent(new Event("input")));
}
var Zo = /* @__PURE__ */ Symbol("_assign");
function Qo(e, t, n) {
	return t && (e = e.trim()), n && (e = se(e)), e;
}
var $o = {
	created(e, { modifiers: { lazy: t, trim: n, number: r } }, i) {
		e[Zo] = Jo(i);
		let a = r || i.props && i.props.type === "number";
		No(e, t ? "change" : "input", (t) => {
			t.target.composing || e[Zo](Qo(e.value, n, a));
		}), (n || a) && No(e, "change", () => {
			e.value = Qo(e.value, n, a);
		}), t || (No(e, "compositionstart", Yo), No(e, "compositionend", Xo), No(e, "change", Xo));
	},
	mounted(e, { value: t }) {
		e.value = t ?? "";
	},
	beforeUpdate(e, { value: t, oldValue: n, modifiers: { lazy: r, trim: i, number: a } }, o) {
		if (e[Zo] = Jo(o), e.composing) return;
		let s = (a || e.type === "number") && !/^0\d/.test(e.value) ? se(e.value) : e.value, c = t ?? "";
		if (s === c) return;
		let l = e.getRootNode();
		(l instanceof Document || l instanceof ShadowRoot) && l.activeElement === e && e.type !== "range" && (r && t === n || i && e.value.trim() === c) || (e.value = c);
	}
}, es = {
	deep: !0,
	created(e, t, n) {
		e[Zo] = Jo(n), No(e, "change", () => {
			let t = e._modelValue, n = is(e), r = e.checked, i = e[Zo];
			if (d(t)) {
				let e = xe(t, n), a = e !== -1;
				if (r && !a) i(t.concat(n));
				else if (!r && a) {
					let n = [...t];
					n.splice(e, 1), i(n);
				}
			} else if (p(t)) {
				let e = new Set(t);
				r ? e.add(n) : e.delete(n), i(e);
			} else i(as(e, r));
		});
	},
	mounted: ts,
	beforeUpdate(e, t, n) {
		e[Zo] = Jo(n), ts(e, t, n);
	}
};
function ts(e, { value: t, oldValue: n }, r) {
	e._modelValue = t;
	let i;
	if (d(t)) i = xe(t, r.props.value) > -1;
	else if (p(t)) i = t.has(r.props.value);
	else {
		if (t === n) return;
		i = be(t, as(e, !0));
	}
	e.checked !== i && (e.checked = i);
}
var ns = {
	deep: !0,
	created(e, { value: t, modifiers: { number: n } }, r) {
		e._modelValue = t, No(e, "change", () => {
			let t = Array.prototype.filter.call(e.options, (e) => e.selected).map((e) => n ? se(is(e)) : is(e));
			e[Zo](e.multiple ? p(e._modelValue) ? new Set(t) : t : t[0]), e._assigning = !0, _n(() => {
				e._assigning = !1;
			});
		}), e[Zo] = Jo(r);
	},
	mounted(e, { value: t }) {
		rs(e, t);
	},
	beforeUpdate(e, { value: t }, n) {
		e._modelValue = t, e[Zo] = Jo(n);
	},
	updated(e, { value: t }) {
		e._assigning || rs(e, t);
	}
};
function rs(e, t) {
	let n = e.multiple, r = d(t);
	if (!(n && !r && !p(t))) {
		for (let i = 0, a = e.options.length; i < a; i++) {
			let a = e.options[i], o = is(a);
			if (n) if (r) {
				let e = typeof o;
				a.selected = e === "string" || e === "number" ? t.some((e) => String(e) === String(o)) : xe(t, o) > -1;
			} else a.selected = t.has(o);
			else if (be(is(a), t)) {
				e.selectedIndex !== i && (e.selectedIndex = i);
				return;
			}
		}
		!n && e.selectedIndex !== -1 && (e.selectedIndex = -1);
	}
}
function is(e) {
	return "_value" in e ? e._value : e.value;
}
function as(e, t) {
	let n = t ? "_trueValue" : "_falseValue";
	return n in e ? e[n] : t;
}
var os = [
	"ctrl",
	"shift",
	"alt",
	"meta"
], ss = {
	stop: (e) => e.stopPropagation(),
	prevent: (e) => e.preventDefault(),
	self: (e) => e.target !== e.currentTarget,
	ctrl: (e) => !e.ctrlKey,
	shift: (e) => !e.shiftKey,
	alt: (e) => !e.altKey,
	meta: (e) => !e.metaKey,
	left: (e) => "button" in e && e.button !== 0,
	middle: (e) => "button" in e && e.button !== 1,
	right: (e) => "button" in e && e.button !== 2,
	exact: (e, t) => os.some((n) => e[`${n}Key`] && !t.includes(n))
}, cs = (e, t) => {
	if (!e) return e;
	let n = e._withMods ||= {}, r = t.join(".");
	return n[r] || (n[r] = ((n, ...r) => {
		for (let e = 0; e < t.length; e++) {
			let r = ss[t[e]];
			if (r && r(n, t)) return;
		}
		return e(n, ...r);
	}));
}, ls = {
	esc: "escape",
	space: " ",
	up: "arrow-up",
	left: "arrow-left",
	right: "arrow-right",
	down: "arrow-down",
	delete: "backspace"
}, us = (e, t) => {
	let n = e._withKeys ||= {}, r = t.join(".");
	return n[r] || (n[r] = ((n) => {
		if (!("key" in n)) return;
		let r = D(n.key);
		if (t.some((e) => e === r || ls[e] === r)) return e(n);
	}));
}, ds = /* @__PURE__ */ s({ patchProp: Go }, Xa), fs;
function ps() {
	return fs ||= zi(ds);
}
var ms = ((...e) => {
	let t = ps().createApp(...e), { mount: n } = t;
	return t.mount = (e) => {
		let r = gs(e);
		if (!r) return;
		let i = t._component;
		!h(i) && !i.render && !i.template && (i.template = r.innerHTML), r.nodeType === 1 && (r.textContent = "");
		let a = n(r, !1, hs(r));
		return r instanceof Element && (r.removeAttribute("v-cloak"), r.setAttribute("data-v-app", "")), a;
	}, t;
});
function hs(e) {
	if (e instanceof SVGElement) return "svg";
	if (typeof MathMLElement == "function" && e instanceof MathMLElement) return "mathml";
}
function gs(e) {
	return g(e) ? document.querySelector(e) : e;
}
//#endregion
//#region src/api.ts
var _s = /* @__PURE__ */ new Map();
async function vs(e, t = {}) {
	let n = await fetch(e, {
		credentials: "same-origin",
		cache: "no-store",
		...t,
		headers: {
			Accept: "application/json",
			...t.headers || {}
		}
	}), r = (n.headers.get("content-type") || "").includes("application/json") ? await n.json() : await n.text();
	if (!n.ok) {
		let e = typeof r == "object" && r ? r.error || r.detail || r.message : r;
		throw Error(String(e || `Request failed (${n.status})`));
	}
	return r;
}
function q(e) {
	let t = _s.get(e);
	if (t) return t;
	let n = (async () => {
		let t = new AbortController(), n = window.setTimeout(() => t.abort(), e === "/api/data" || e === "/api/community/status?storage=true" ? 12e4 : 2e4);
		try {
			return await vs(e, { signal: t.signal });
		} finally {
			window.clearTimeout(n), _s.delete(e);
		}
	})();
	return _s.set(e, n), n;
}
function ys(e, t = {}) {
	return vs(e, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(t)
	});
}
function bs(e, t) {
	return vs(e, {
		method: "PUT",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(t)
	});
}
//#endregion
//#region src/liveUpdates.ts
function xs(e, t = window, n = document) {
	let r = null, i = 0, a = !0, o = !1, s = !1, c = !1, l = 0, u = "", d = 0;
	function f() {
		t.clearTimeout(i), !a && n.visibilityState !== "hidden" && (i = t.setTimeout(() => void p(), 1500));
	}
	async function p() {
		if (a || n.visibilityState === "hidden" || s) return;
		t.clearTimeout(i), o && Date.now() - d > 2e4 && (h(), e.state("reconnecting")), g();
		let r = c || Date.now() - l >= 5e3;
		if (c = !1, o && !r) {
			f();
			return;
		}
		s = !0;
		try {
			await e.synchronize({
				status: !o,
				panels: r
			}), r && (l = Date.now());
		} catch {} finally {
			s = !1, c && !a ? p() : f();
		}
	}
	function m() {
		c = !0, p();
	}
	function h() {
		r?.close(), r = null, o = !1, t.clearTimeout(i);
	}
	function g() {
		if (r || a || n.visibilityState === "hidden") return;
		if (typeof t.EventSource != "function") {
			e.state("polling");
			return;
		}
		e.state("connecting");
		let i;
		try {
			i = new t.EventSource("/api/events");
		} catch {
			e.state("polling");
			return;
		}
		r = i, i.onopen = () => {
			r === i && (o = !0, d = Date.now(), e.state("live"), m());
		}, i.addEventListener("trainer", (t) => {
			if (!(r !== i || a)) try {
				let n = JSON.parse(t.data);
				if (!n.training || typeof n.revision != "string") return;
				d = Date.now(), e.training(n.training), u !== n.revision && (u = n.revision, m());
			} catch {}
		}), i.addEventListener("heartbeat", () => {
			r === i && (d = Date.now());
		}), i.onerror = () => {
			r === i && (o = !1, e.state("reconnecting"), i.readyState === 2 && (i.close(), r = null), m());
		};
	}
	function _() {
		if (!a) {
			if (n.visibilityState === "hidden") {
				h(), e.state("paused");
				return;
			}
			g(), m();
		}
	}
	return {
		refresh: m,
		start() {
			a && (a = !1, n.addEventListener("visibilitychange", _), t.addEventListener("focus", _), t.addEventListener("online", _), _());
		},
		stop() {
			a = !0, c = !1, h(), n.removeEventListener("visibilitychange", _), t.removeEventListener("focus", _), t.removeEventListener("online", _);
		}
	};
}
//#endregion
//#region src/trainerStore.ts
var Ss = () => ({
	running: !1,
	exit_code: null,
	log_lines: [],
	progress: null
}), Cs = () => ({
	personal: [],
	negative: [],
	personal_count: 0,
	negative_count: 0
}), ws = () => ({
	items: [],
	captured_count: 0,
	personal_count: 0,
	negative_count: 0
}), Ts = () => ({
	items: [],
	total_size_bytes: 0,
	total_file_count: 0
}), Es = () => ({
	enabled: !1,
	wake_phrase: "",
	language: "en",
	english_accent: "mixed",
	stt_engine: "faster_whisper",
	minimum_transcript_chars: 2,
	delete_confirmed_wakes: !1,
	promote_close_misses: !1,
	schedule_hours: 24,
	minimum_new_negatives: 3,
	advertised_base_url: "",
	tater_url: "http://127.0.0.1:8501",
	notify_satellites: !0,
	train_microwakeword: !0,
	train_openwakeword: !1,
	train_nanowakeword_cnn: !1,
	train_nanowakeword_gru: !1,
	generated_negative_phrases: ""
}), J = /* @__PURE__ */ Ft({
	activeView: "home",
	selectedWord: "",
	wizardStep: 0,
	wizardRetrain: !1,
	trainingStages: [],
	trainingTargets: [],
	initialized: !1,
	liveState: "connecting",
	busy: /* @__PURE__ */ new Set(),
	phrase: "",
	language: "en",
	englishAccent: "mixed",
	ttsMode: "hybrid",
	pocketSetupOpen: !1,
	trainMicroWakeWord: !0,
	trainOpenWakeWord: !1,
	trainNanoWakeWordCnn: !1,
	trainNanoWakeWordGru: !1,
	generatedNegativePhrases: "",
	languages: [{
		code: "en",
		label: "English (en)",
		engines: ["qwen3", "pocket"]
	}],
	englishAccents: [
		{
			code: "mixed",
			label: "Mixed English"
		},
		{
			code: "australian",
			label: "Australian"
		},
		{
			code: "american",
			label: "American"
		},
		{
			code: "british",
			label: "British"
		},
		{
			code: "canadian",
			label: "Canadian"
		},
		{
			code: "irish",
			label: "Irish"
		},
		{
			code: "scottish",
			label: "Scottish"
		},
		{
			code: "new_zealand",
			label: "New Zealand"
		},
		{
			code: "indian",
			label: "Indian"
		},
		{
			code: "south_african",
			label: "South African"
		}
	],
	session: {},
	samples: Cs(),
	captured: ws(),
	training: Ss(),
	trainingOverview: null,
	auto: {},
	autoForm: Es(),
	wakeWords: [],
	wakeWordLibrary: [],
	libraryLoaded: !1,
	modelHistory: [],
	managedData: Ts(),
	selectedFiles: [],
	sampleBucket: "personal",
	samplePage: {
		personal: 0,
		negative: 0
	},
	uploadProgress: 0,
	uploadLabel: "No upload in progress",
	uploadDetail: "Choose files and upload when you are ready.",
	consoleOpen: !1,
	taterLinkOpen: !1,
	trimItem: null,
	trimBucket: "personal",
	toast: {
		message: "",
		tone: "success",
		serial: 0
	}
}), Ds = !!(window.__wakeWordTrainerMac?.dataFolderPicker && window.webkit?.messageHandlers?.wakeWordTrainerStorage), Os = null, ks = Es(), As = /* @__PURE__ */ new Map(), js = /* @__PURE__ */ new Map(), Ms = 0, Ns = K(() => Number(J.samples.personal_count ?? J.session.takes_received ?? 0)), Ps = K(() => Number(J.samples.negative_count ?? J.captured.negative_count ?? 0)), Fs = K(() => J.languages.find((e) => e.code === J.language) || J.languages[0]), Is = K(() => {
	let e = Fs.value?.engines?.length ? Fs.value.engines : ["qwen3", "pocket"], t = J.ttsMode === "piper" ? e.filter((e) => e === "piper") : J.ttsMode === "hybrid" ? e : e.filter((e) => e === "piper" || e === "pocket"), n = {
		qwen3: "Qwen3",
		pocket: "Pocket TTS",
		piper: "Piper"
	}, r = J.ttsMode === "piper" ? "Legacy" : J.ttsMode === "piper_pocket" ? "Lightweight cloning" : Vs(Fs.value?.quality || "experimental");
	return `${t.map((e) => n[e] || e).join(" + ") || "Unavailable"} · ${r}`;
}), Ls = K(() => !!(J.training.running || J.training.exit_code !== null || J.training.log_lines?.length)), Rs = K(() => J.samples[J.sampleBucket] || []), zs = K(() => !!J.auto.trainer_link?.linked), Bs = K(() => {
	let e = J.auto.stt_engines;
	return Array.isArray(e) && e.length ? e : [{
		id: "faster_whisper",
		label: "Faster Whisper"
	}, {
		id: "parakeet_onnx",
		label: "Parakeet ONNX"
	}];
});
function Vs(e) {
	return String(e || "").replaceAll("_", " ").replace(/\b\w/g, (e) => e.toUpperCase());
}
function Y(e) {
	return e ? J.busy.has(e) : J.busy.size > 0;
}
function X(e, t) {
	t ? J.busy.add(e) : J.busy.delete(e);
}
function Z(e, t = "success") {
	J.toast = {
		message: String(e || ""),
		tone: t,
		serial: J.toast.serial + 1
	};
}
function Q(e, t) {
	Z(e instanceof Error ? e.message : t, "error");
}
function Hs(e) {
	J.training = e;
	let t = e.progress;
	if (t?.stage) {
		let n = J.trainingStages.at(-1);
		!n || n.stage !== t.stage ? (n && n.status === "running" && (n.status = t.status === "failed" ? "failed" : "complete"), J.trainingStages.push({
			stage: t.stage,
			label: t.label,
			status: t.status || (e.running ? "running" : e.exit_code === 0 ? "complete" : "failed")
		}), J.trainingStages.length > 40 && J.trainingStages.shift()) : (n.label = t.label, n.status = t.status || (e.running ? "running" : e.exit_code === 0 ? "complete" : "failed"));
	}
}
function Us(e, t = !0, n = !0) {
	let r = J.session;
	J.session = e || {}, Array.isArray(e.available_languages) && e.available_languages.length && (J.languages = e.available_languages), Array.isArray(e.available_english_accents) && e.available_english_accents.length && (J.englishAccents = e.available_english_accents), e.raw_phrase && (t || J.phrase === (r.raw_phrase || "")) && (J.phrase = e.raw_phrase), e.language && (t || J.language === (r.language || "en")) && (J.language = e.language), e.english_accent && (t || J.englishAccent === (r.english_accent || "mixed")) && (J.englishAccent = e.english_accent), e.tts_mode && (t || J.ttsMode === (r.tts_mode || "hybrid")) && (J.ttsMode = e.tts_mode === "modern" ? "piper_pocket" : e.tts_mode), t && n && e.training && Hs(e.training);
}
async function Ws(e = !0) {
	let t = await q("/api/session");
	return Us(t, e, !Os), t;
}
async function Gs() {
	if (!J.phrase.trim()) {
		Z("Enter a wake phrase first.", "warning");
		return;
	}
	X("session", !0);
	try {
		let e = await ys("/api/start_session", {
			phrase: J.phrase.trim(),
			language: J.language,
			english_accent: J.englishAccent,
			tts_mode: J.ttsMode
		});
		Us(e), await dc(!0), Z(`Session ${e.safe_word || "started"} is ready.`);
	} catch (e) {
		Q(e, "Session failed to start.");
	} finally {
		X("session", !1);
	}
}
async function Ks() {
	let e = !!J.training.running;
	if (!(e && !window.confirm("Training is running. Stop training cleanly and end this session?"))) {
		X("session", !0);
		try {
			Us(await ys("/api/stop_session")), Z(e ? "Training stopped cleanly and the session ended." : "Session ended. You can edit the wake phrase now.");
		} catch (t) {
			e && Nc(), Q(t, "Session could not be stopped.");
		} finally {
			X("session", !1);
		}
	}
}
function qs() {
	if (!J.phrase.trim() || !("speechSynthesis" in window)) return;
	let e = new SpeechSynthesisUtterance(J.phrase.trim());
	e.lang = J.language, window.speechSynthesis.cancel(), window.speechSynthesis.speak(e);
}
function Js() {
	let e = Fs.value?.engines || [], t = e.some((e) => e !== "piper"), n = e.includes("piper");
	J.ttsMode === "modern" && (J.ttsMode = "piper_pocket"), J.ttsMode === "piper_pocket" && !e.includes("pocket") && (J.ttsMode = n ? "piper" : "hybrid"), J.ttsMode === "hybrid" && !t && n && (J.ttsMode = "piper"), J.ttsMode === "piper" && !n && (J.ttsMode = "hybrid"), (J.language !== "en" || J.ttsMode === "piper") && (J.englishAccent = "mixed");
}
async function Ys(e = !1) {
	e || X("samples", !0);
	try {
		let e = await q("/api/samples");
		J.samples = {
			...Cs(),
			...e
		};
		for (let e of ["personal", "negative"]) {
			let t = Math.max(0, Math.ceil((J.samples[e]?.length || 0) / 50) - 1);
			J.samplePage[e] = Math.min(J.samplePage[e], t);
		}
		return e;
	} finally {
		e || X("samples", !1);
	}
}
async function Xs(e = !1) {
	e || X("captured", !0);
	try {
		let e = await q("/api/captured_audio"), t = new Map(J.captured.items.map((e) => [`${e.capture_scope || ""}/${e.saved_as}`, e])), n = /* @__PURE__ */ new Map();
		for (let r of e.items || []) {
			let e = `${r.capture_scope || ""}/${r.saved_as}`, i = t.get(e);
			n.set(e, r.review_wake_word), i && As.has(e) && i.review_wake_word !== As.get(e) && (r.review_wake_word = i.review_wake_word);
		}
		return As.clear(), n.forEach((e, t) => As.set(t, e)), J.captured = {
			...ws(),
			...e
		}, e;
	} finally {
		e || X("captured", !1);
	}
}
function Zs(e) {
	let t = e.target;
	J.selectedFiles = Array.from(t.files || []);
}
function Qs(e, t, n) {
	return new Promise((r, i) => {
		let a = new XMLHttpRequest(), o = new FormData();
		o.append("file", e, e.name), a.open("POST", "/api/upload_personal_sample"), a.responseType = "json", a.upload.onprogress = (r) => {
			r.lengthComputable && (J.uploadProgress = Math.round((t + r.loaded / r.total) / n * 100), J.uploadLabel = `Uploading ${e.name} (${t + 1}/${n})`, J.uploadDetail = "Sending and normalizing the recording.");
		}, a.onload = () => {
			let t = a.response || {};
			a.status >= 200 && a.status < 300 ? r(t) : i(Error(t.error || `Upload failed for ${e.name}`));
		}, a.onerror = () => i(/* @__PURE__ */ Error(`Upload failed for ${e.name}`)), a.send(o);
	});
}
async function $s(e) {
	if (!J.session.safe_word) {
		Z("Start a trainer session before uploading samples.", "warning");
		return;
	}
	if (J.selectedFiles.length) {
		X("upload", !0);
		try {
			let t = [...J.selectedFiles];
			for (let e = 0; e < t.length; e += 1) await Qs(t[e], e, t.length);
			J.uploadProgress = 100, J.uploadLabel = "Upload complete", J.uploadDetail = `${t.length} sample${t.length === 1 ? "" : "s"} saved in the required training format.`, J.selectedFiles = [], e && (e.value = ""), await Promise.all([Ws(), Ys(!0)]), Z("Personal samples uploaded.");
		} catch (e) {
			J.uploadProgress = 0, Q(e, "Sample upload failed.");
		} finally {
			X("upload", !1);
		}
	}
}
async function ec(e, t) {
	if (t === "discard" && !window.confirm(`Discard ${e.saved_as} from the captured-audio inbox?`)) return;
	let n = String(e.capture_scope || "").trim(), r = String(e.review_wake_word || e.dataset_wake_word || "").trim();
	if (t !== "discard" && !r) {
		Z("Choose the saved wake word this clip should train first.", "warning");
		return;
	}
	let i = new URLSearchParams();
	n && i.set("capture_word", n), t !== "discard" && i.set("target_word", r), X("review", !0);
	try {
		await ys(`/api/captured_audio/${encodeURIComponent(e.saved_as)}/${t}?${i.toString()}`), await Promise.all([
			Ws(),
			Xs(!0),
			Ys(!0)
		]), Z(t === "approve_personal" ? `Clip added to ${r} positives.` : t === "mark_negative" ? `Clip added to ${r} negatives.` : "Clip discarded.");
	} catch (e) {
		Q(e, "Review action failed.");
	} finally {
		X("review", !1);
	}
}
async function tc(e, t) {
	if (window.confirm(`Remove ${e.saved_as} from ${t} samples?`)) {
		X("review", !0);
		try {
			await vs(`/api/samples/${t}/${encodeURIComponent(e.saved_as)}`, { method: "DELETE" }), await Ys(!0), Z("Sample removed.");
		} catch (e) {
			Q(e, "Sample removal failed.");
		} finally {
			X("review", !1);
		}
	}
}
async function nc(e, t) {
	if (!window.confirm(`Revert ${e.saved_as} to its pre-trim version?`)) return;
	let n = new FormData();
	n.append("bucket", t), n.append("file_name", e.saved_as), X("review", !0);
	try {
		await vs("/api/samples/revert", {
			method: "POST",
			body: n
		}), await Ys(!0), Z("Original sample restored.");
	} catch (e) {
		Q(e, "Sample revert failed.");
	} finally {
		X("review", !1);
	}
}
async function rc(e) {
	let t = e === "personal" ? Ns.value : Ps.value;
	if (!(!t || !window.confirm(`Clear ${t} ${e} sample${t === 1 ? "" : "s"}?`))) {
		X("review", !0);
		try {
			await ys(e === "personal" ? "/api/reset_recordings" : "/api/reset_negative_samples"), await Promise.all([
				Ws(),
				Ys(!0),
				Xs(!0)
			]), Z(`${Vs(e)} samples cleared.`);
		} catch (e) {
			Q(e, "Samples could not be cleared.");
		} finally {
			X("review", !1);
		}
	}
}
function ic(e, t) {
	J.auto = e || {};
	let n = {
		...Es(),
		...e.config || {}
	};
	Array.isArray(e.config?.generated_negative_phrases) && (n.generated_negative_phrases = e.config.generated_negative_phrases.join("\n")), n.wake_phrase ||= J.session.raw_phrase || "", n.language ||= J.session.language || "en", n.english_accent ||= J.session.english_accent || "mixed", String(n.language).toLowerCase().startsWith("en") || (n.english_accent = "mixed");
	for (let e of Object.keys(n)) (t || J.autoForm[e] === ks[e]) && Object.assign(J.autoForm, { [e]: n[e] });
	ks = { ...n };
}
async function ac(e = !1) {
	let t = await q("/api/auto_train");
	return ic(t, e), t;
}
async function oc() {
	if (![
		J.autoForm.train_microwakeword,
		J.autoForm.train_openwakeword,
		J.autoForm.train_nanowakeword_cnn,
		J.autoForm.train_nanowakeword_gru
	].some(Boolean)) {
		Z("Select at least one model for Auto Training.", "warning");
		return;
	}
	X("auto", !0);
	try {
		let e = await bs("/api/auto_train", J.autoForm);
		ic(e, !0), Z(e.config?.enabled ? "Auto Training saved and enabled." : "Auto Training saved.");
	} catch (e) {
		Q(e, "Auto Training settings failed to save.");
	} finally {
		X("auto", !1);
	}
}
async function sc(e) {
	X("auto", !0);
	try {
		let t = await ys("/api/auto_train/action", { action: e });
		if (ic(t, !1), e === "train_now") {
			J.trainingStages = [];
			let e = J.auto.config || J.autoForm;
			J.trainingTargets = [
				...e.train_microwakeword ? ["MicroWakeWord"] : [],
				...e.train_openwakeword ? ["openWakeWord"] : [],
				...e.train_nanowakeword_cnn ? ["NanoWakeWord CNN"] : [],
				...e.train_nanowakeword_gru ? ["NanoWakeWord GRU"] : []
			], J.training = {
				...Ss(),
				running: !0
			}, J.activeView = "training", Nc();
		}
		Z(e === "review_now" ? `${Number(t.queued || 0)} clips queued for review.` : e === "train_now" ? "Training started." : "Wake word published.");
	} catch (e) {
		Q(e, "Auto Training action failed.");
	} finally {
		X("auto", !1);
	}
}
async function cc(e, t) {
	X("link", !0);
	try {
		return await ys("/api/tater_link/claim", {
			tater_url: e.trim(),
			pairing_code: t.trim()
		}), J.autoForm.tater_url = e.trim(), await ac(!1), Z("Trainer linked securely to Tater."), !0;
	} catch (e) {
		return Q(e, "Tater link failed."), !1;
	} finally {
		X("link", !1);
	}
}
async function lc() {
	if (window.confirm("Unlink this trainer from Tater?")) {
		X("auto", !0);
		try {
			await ys("/api/tater_link/unlink"), await ac(!1), Z("Trainer unlinked from Tater.", "warning");
		} catch (e) {
			Q(e, "Tater unlink failed.");
		} finally {
			X("auto", !1);
		}
	}
}
async function uc(e = !1) {
	e || X("firmware", !0);
	try {
		let e = await q("/api/trained_wake_words/catalog");
		J.wakeWords = Array.isArray(e.wake_words) ? e.wake_words : [];
	} finally {
		e || X("firmware", !1);
	}
}
async function dc(e = !1, t = !1) {
	e || X("library", !0);
	try {
		let e = await q(`/api/wake_word_library${t ? "?include_usage=false" : ""}`), n = new Map(J.wakeWordLibrary.map((e) => [e.safe_word, e]));
		J.wakeWordLibrary = Array.isArray(e.words) ? e.words.map((e) => ({
			...n.get(e.safe_word),
			...e
		})) : [], J.libraryLoaded = !0, J.modelHistory = (await Promise.all(J.wakeWordLibrary.map(async (e) => {
			let n = JSON.stringify([
				e.run_count,
				e.published_run_id,
				e.latest_run
			]);
			if (t && js.get(e.safe_word) === n) return J.modelHistory.filter((t) => t.safe_word === e.safe_word);
			try {
				let t = await q(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}/history`);
				return js.set(e.safe_word, n), Array.isArray(t.runs) ? t.runs : [];
			} catch {
				return J.modelHistory.filter((t) => t.safe_word === e.safe_word);
			}
		}))).flat().sort((e, t) => String(t.completed_at || "").localeCompare(String(e.completed_at || "")));
	} finally {
		e || X("library", !1);
	}
}
async function fc(e) {
	if (J.session.safe_word && J.session.safe_word !== e.safe_word) {
		Z("Stop the current session before switching saved wake words.", "warning");
		return;
	}
	if (J.session.safe_word === e.safe_word) {
		Z(`${e.phrase} is already active.`);
		return;
	}
	J.phrase = e.phrase, e.language && (J.language = e.language), e.english_accent && (J.englishAccent = e.english_accent), e.tts_mode && (J.ttsMode = e.tts_mode === "modern" ? "piper_pocket" : e.tts_mode), Js(), await Gs(), await Promise.all([Ys(!0), dc(!0)]);
}
async function pc(e, t) {
	if (J.training.running) {
		Z("Wait for training to finish before changing the published version.", "warning");
		return;
	}
	X("version-publish", !0);
	try {
		await ys(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}/runs/${encodeURIComponent(t.run_id)}/publish`), await Promise.all([uc(!0), dc(!0)]), Z(`Version ${t.version || t.run_id} is now current for ${e.phrase}. Publish through Tater when you want satellites to use it.`);
	} catch (e) {
		Q(e, "The published version could not be changed.");
	} finally {
		X("version-publish", !1);
	}
}
async function mc(e, t) {
	if (t.is_current || J.training.running || Y("version-delete") || Y("version-publish")) return;
	let n = t.version ? `version ${t.version}` : "this version";
	if (window.confirm(`Delete ${n} of “${e.phrase}”? Its saved results, model files, and version links will be removed.`)) {
		X("version-delete", !0);
		try {
			let n = await vs(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}/runs/${encodeURIComponent(t.run_id)}`, { method: "DELETE" });
			J.modelHistory = J.modelHistory.filter((n) => n.safe_word !== e.safe_word || n.run_id !== t.run_id), js.delete(e.safe_word), await Promise.allSettled([dc(!0)]), n.files_removed ? Z("Version deleted.") : Z("Version removed from history. Some files could not be removed from disk.", "warning");
		} catch (e) {
			Q(e, "The version could not be deleted.");
		} finally {
			X("version-delete", !1);
		}
	}
}
async function hc(e) {
	if (J.training.running || Y("word-delete") || Y("version-delete") || Y("version-publish")) return;
	let t = window.prompt(`Permanently delete “${e.phrase}” and all its recordings, models, and versions? Type the exact wake phrase to confirm.`);
	if (t !== null) {
		if (t !== e.phrase) {
			Z("Enter the exact wake phrase to confirm deletion.", "warning");
			return;
		}
		X("word-delete", !0);
		try {
			await vs(`/api/wake_word_library/${encodeURIComponent(e.safe_word)}`, {
				method: "DELETE",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ confirmation: t })
			}), J.wakeWordLibrary = J.wakeWordLibrary.filter((t) => t.safe_word !== e.safe_word), J.modelHistory = J.modelHistory.filter((t) => t.safe_word !== e.safe_word), J.wakeWords = J.wakeWords.filter((t) => t.key !== e.safe_word), js.delete(e.safe_word), J.selectedWord === e.safe_word && (J.selectedWord = "", J.activeView = "firmware");
			let n = e.phrase.trim().toLowerCase().replace(/\s+/g, " "), r = JSON.stringify([n, e.language || J.language]);
			bc.delete(r), xc.delete(r), Cc === r && (Cc = "", J.generatedNegativePhrases = ""), J.session.safe_word === e.safe_word && (J.session = {
				...J.session,
				safe_word: "",
				raw_phrase: ""
			}, J.phrase = "", J.samples = Cs()), await Promise.allSettled([
				dc(!0),
				uc(!0),
				Ws(!1),
				Ys(!0),
				Xs(!0),
				ac()
			]), Z(`“${e.phrase}” deleted.`);
		} catch (e) {
			Q(e, "The wake word could not be deleted.");
		} finally {
			X("word-delete", !1);
		}
	}
}
async function gc(e = !1) {
	e || X("data", !0);
	try {
		let e = await q("/api/data");
		return J.managedData = {
			...Ts(),
			...e
		}, Ms = Date.now(), e;
	} finally {
		e || X("data", !1);
	}
}
function _c() {
	let e = window.webkit?.messageHandlers?.wakeWordTrainerStorage;
	if (!Ds || !e) {
		Z("Open this page in the WakeWord Trainer Mac app to change the data folder.", "warning");
		return;
	}
	e.postMessage({ action: "choose" });
}
async function vc(e) {
	if (!e.file_count) return;
	let t = `${Hc(e.size_bytes)} · ${Number(e.file_count).toLocaleString()} file${e.file_count === 1 ? "" : "s"}`, n = e.rebuild_note ? `\n\n${e.rebuild_note}` : "";
	if (window.confirm(`Permanently delete ${e.label} (${t})?${n}\n\nThis cannot be undone.`)) {
		X("data-delete", !0);
		try {
			let t = await vs(`/api/data/${encodeURIComponent(e.id)}`, { method: "DELETE" });
			J.managedData = {
				...Ts(),
				...t
			}, await Promise.allSettled([
				Ws(),
				Ys(!0),
				Xs(!0),
				uc(!0)
			]), Z(`${e.label} deleted. ${Hc(e.size_bytes)} released.`);
		} catch (t) {
			Q(t, `${e.label} could not be deleted.`);
		} finally {
			X("data-delete", !1);
		}
	}
}
async function yc(e) {
	try {
		await navigator.clipboard.writeText(e), Z("Wake-word JSON URL copied.");
	} catch (e) {
		Q(e, "Clipboard unavailable.");
	}
}
var bc = /* @__PURE__ */ new Map(), xc = /* @__PURE__ */ new Set(), Sc = /* @__PURE__ */ new Map(), Cc = "";
function wc(e) {
	return e.toLowerCase().split(/[-_]/, 1)[0] === "en";
}
function Tc(e) {
	let t = (e ? J.autoForm.wake_phrase : J.session.raw_phrase || J.phrase).trim(), n = e ? J.autoForm.language : J.session.language || J.language;
	return {
		phrase: t,
		language: n,
		key: JSON.stringify([t.toLowerCase().replace(/\s+/g, " "), n])
	};
}
async function Ec({ scheduled: e = !1, automatic: t = !1 } = {}) {
	let { phrase: n, language: r, key: i } = Tc(e);
	if (!e && n && Cc !== i && (Cc && (bc.set(Cc, J.generatedNegativePhrases), J.generatedNegativePhrases = bc.get(i) || ""), Cc = i), !n || !wc(r)) return;
	let a = () => e ? J.autoForm.generated_negative_phrases : J.generatedNegativePhrases, o = a();
	if (t && (o.trim() || xc.has(i))) return;
	let s = e ? "suggest-scheduled-rejects" : "suggest-rejects";
	if (!t && Y(s)) return;
	t && xc.add(i);
	let c = Symbol();
	Sc.set(s, c), X(s, !0);
	try {
		let { phrases: l } = await q(`/api/reject_phrase_suggestions?${new URLSearchParams({
			phrase: n,
			language: r
		})}`);
		if (Sc.get(s) !== c || Tc(e).key !== i) {
			t && xc.delete(i);
			return;
		}
		let u = a();
		if (t && u !== o) return;
		let d = new Set(u.split(/[\n,]+/).map((e) => e.trim().toLowerCase().replace(/\s+/g, " "))), f = l.filter((e) => !d.has(e.toLowerCase()));
		if (!f.length) {
			t || Z("No additional sound-alikes were found.");
			return;
		}
		let p = [u.trimEnd(), ...f].filter(Boolean).join("\n");
		e ? J.autoForm.generated_negative_phrases = p : J.generatedNegativePhrases = p;
	} catch (e) {
		t ? xc.delete(i) : Q(e, "Sound-alike suggestions are unavailable.");
	} finally {
		Sc.get(s) === c && (Sc.delete(s), X(s, !1));
	}
}
async function Dc() {
	if (![
		J.trainMicroWakeWord,
		J.trainOpenWakeWord,
		J.trainNanoWakeWordCnn,
		J.trainNanoWakeWordGru
	].some(Boolean)) {
		Z("Select at least one wake-word model to train.", "warning");
		return;
	}
	if (J.ttsMode !== "piper" && Fs.value?.engines?.includes("pocket")) try {
		if (!(await q(`/api/pocket/status?language=${encodeURIComponent(J.language)}`)).ready) {
			J.pocketSetupOpen = !0, Z("Complete the Pocket agreement and voice setup before using Pocket in training.", "warning");
			return;
		}
	} catch (e) {
		Q(e, "Pocket setup could not be checked."), J.pocketSetupOpen = !0;
		return;
	}
	await Promise.all([Ws(), Ys(!0)]), J.trainingTargets = [
		...J.trainMicroWakeWord ? ["MicroWakeWord", "Wake boundary"] : [],
		...J.trainOpenWakeWord ? ["openWakeWord"] : [],
		...J.trainNanoWakeWordCnn ? ["NanoWakeWord CNN"] : [],
		...J.trainNanoWakeWordGru ? ["NanoWakeWord GRU"] : []
	], X("training-start", !0), J.trainingStages = [], J.training = {
		running: !0,
		exit_code: null,
		log_lines: ["Waiting for training output…"]
	}, J.activeView = "training";
	try {
		await ys("/api/train", {
			allow_no_personal: !0,
			train_microwakeword: J.trainMicroWakeWord,
			train_openwakeword: J.trainOpenWakeWord,
			train_nanowakeword_cnn: J.trainNanoWakeWordCnn,
			train_nanowakeword_gru: J.trainNanoWakeWordGru,
			generated_negative_phrases: J.generatedNegativePhrases
		}), Nc();
	} catch (e) {
		J.training = {
			running: !1,
			exit_code: 1,
			log_lines: [e instanceof Error ? e.message : String(e)]
		}, Q(e, "Training could not start.");
	} finally {
		X("training-start", !1);
	}
}
async function Oc() {
	if (!J.session.safe_word) {
		Z("Select or start a saved wake word first.", "warning");
		return;
	}
	if (!J.wakeWordLibrary.find((e) => e.safe_word === J.session.safe_word)?.boundary_only_ready) {
		Z("Run one full MicroWakeWord training for this word before training its boundary only.", "warning");
		return;
	}
	J.trainingTargets = ["Wake boundary"], X("boundary-start", !0), J.trainingStages = [], J.training = {
		running: !0,
		exit_code: null,
		log_lines: ["Preparing cached data for boundary-only training…"]
	}, J.activeView = "training";
	try {
		await ys("/api/train", {
			allow_no_personal: !0,
			train_boundary_only: !0,
			train_microwakeword: !1,
			train_openwakeword: !1,
			train_nanowakeword_cnn: !1,
			train_nanowakeword_gru: !1,
			generated_negative_phrases: J.generatedNegativePhrases
		}), Nc();
	} catch (e) {
		J.training = {
			running: !1,
			exit_code: 1,
			log_lines: [e instanceof Error ? e.message : String(e)]
		}, Q(e, "Boundary training could not start.");
	} finally {
		X("boundary-start", !1);
	}
}
async function kc(e = "") {
	J.trainingTargets = ["openWakeWord"], X("oww-retry", !0), J.trainingStages = [], J.training = {
		running: !0,
		exit_code: null,
		log_lines: ["Starting openWakeWord-only retry…"]
	}, J.activeView = "training";
	try {
		await ys("/api/train_openwakeword", { safe_word: e }), Nc();
	} catch (e) {
		J.training = {
			running: !1,
			exit_code: 1,
			log_lines: [e instanceof Error ? e.message : String(e)]
		}, Q(e, "openWakeWord retry could not start.");
	} finally {
		X("oww-retry", !1);
	}
}
async function Ac(e, t = "") {
	let n = e.toLowerCase();
	J.trainingTargets = [`NanoWakeWord ${n.toUpperCase()}`], X("nww-revalidate", !0), J.trainingStages = [], J.training = {
		running: !0,
		exit_code: null,
		log_lines: [`Revalidating existing NanoWakeWord ${n.toUpperCase()} candidate…`]
	}, J.activeView = "training";
	try {
		await ys("/api/revalidate_nanowakeword", {
			architecture: n,
			safe_word: t
		}), Nc();
	} catch (e) {
		J.training = {
			running: !1,
			exit_code: 1,
			log_lines: [e instanceof Error ? e.message : String(e)]
		}, Q(e, "NanoWakeWord candidate revalidation could not start.");
	} finally {
		X("nww-revalidate", !1);
	}
}
function jc(e) {
	if (Y("session") || [
		"training-start",
		"boundary-start",
		"oww-retry",
		"nww-revalidate"
	].some(Y)) return;
	let t = J.training.running;
	!t && e.running && (J.trainingStages = [], J.trainingTargets = [], J.trainingOverview = null, Fc = -Infinity), Hs({
		...Ss(),
		...e
	}), t && !e.running && (Fc = -Infinity, Os?.refresh(), e.exit_code !== null && Z(e.exit_code === 0 ? "Training finished successfully." : `Training ended with exit ${e.exit_code}.`, e.exit_code === 0 ? "success" : "error"));
}
async function Mc(e) {
	if (Y()) return;
	let t = [];
	e.status && t.push(q("/api/train_status").then((e) => jc(e.training || Ss()))), e.panels && (t.push(Rc()), t.push(Ws(!1), Ys(!0), Xs(!0), ac(!1), uc(!0), dc(!0, !0)), J.activeView === "data" && Date.now() - Ms >= 3e4 && (Ms = Date.now(), gc(!0).catch(() => void 0))), await Promise.allSettled(t);
}
function Nc() {
	Os?.refresh();
}
var Pc = 0, Fc = -Infinity, Ic = !1, Lc = null;
function Rc() {
	if (Lc) return Lc;
	if (Date.now() - Fc < 15e3) return Promise.resolve();
	Fc = Date.now();
	let e = Pc;
	return Lc = (async () => {
		try {
			let t;
			try {
				t = await q(Ic ? "/static/training-overview.json" : "/api/training_overview");
			} catch (e) {
				if (Ic || !/Not Found|404/i.test(String(e))) throw e;
				Ic = !0, t = await q("/static/training-overview.json");
			}
			let n = t.overview;
			if (e !== Pc || !n || !Array.isArray(n.stages) || Ic && (!t.generated_at || Date.now() - Number(t.generated_at) > 45e3) || n.run_id && J.training.run_id && n.run_id !== J.training.run_id || n.safe_word && J.training.safe_word && n.safe_word !== J.training.safe_word || !!n.running !== J.training.running) return;
			J.trainingOverview = n;
		} catch {}
	})().finally(() => {
		Lc = null;
	}), Lc;
}
async function zc() {
	let e = ++Pc;
	X("bootstrap", !0);
	try {
		let t = await q("/api/session");
		if (e !== Pc) return;
		Us(t), Js();
	} catch {}
	e === Pc && (X("bootstrap", !1), J.training.running && (J.activeView = "training"), J.initialized = !0, Os?.stop(), Os = xs({
		synchronize: Mc,
		training: (e) => jc(e),
		state: (e) => {
			J.liveState = e;
		}
	}), Os.start());
}
function Bc() {
	Pc += 1, X("bootstrap", !1), Os?.stop(), Os = null, Fc = -Infinity;
}
function Vc(e) {
	if (!e) return "";
	let t = new Date(String(e));
	return Number.isNaN(t.getTime()) ? String(e) : t.toLocaleString();
}
function Hc(e) {
	let t = Math.max(0, Number(e) || 0);
	if (t < 1024) return `${Math.round(t)} B`;
	let n = [
		"KB",
		"MB",
		"GB",
		"TB"
	], r = t / 1024, i = n[0];
	for (let e = 1; e < n.length && r >= 1024; e += 1) r /= 1024, i = n[e];
	return `${r >= 10 ? r.toFixed(1) : r.toFixed(2)} ${i}`;
}
function Uc(e) {
	if (!e) return "16 kHz · mono · 16-bit WAV";
	let t = Number(e.sample_rate || e.sample_rate_hz || 16e3), n = Number(e.channels || 1) === 1 ? "mono" : `${e.channels} channels`, r = Number(e.bits_per_sample || e.sample_width_bits || 16);
	return `${Math.round(t / 1e3)} kHz · ${n} · ${r}-bit`;
}
function Wc(e) {
	if (e.blocked_by_vad) return {
		label: "Blocked by VAD",
		tone: "warning"
	};
	let t = String(e.event_type || "").toLowerCase();
	return t.includes("close") ? {
		label: e.capture_label || "Close miss",
		tone: "warning"
	} : t.includes("false") ? {
		label: e.capture_label || "False trigger",
		tone: "error"
	} : t.includes("wake") || t.includes("detect") ? {
		label: e.capture_label || "Wake trigger",
		tone: "success"
	} : {
		label: e.capture_label || "Captured",
		tone: "neutral"
	};
}
function Gc(e, t) {
	return e.audio_url || `/api/audio/${t}/${encodeURIComponent(e.saved_as)}`;
}
//#endregion
//#region src/components/AudioTrimModal.vue?vue&type=script&setup=true&lang.ts
var Kc = {
	class: "modal trim-modal",
	role: "dialog",
	"aria-modal": "true",
	"aria-label": "Trim audio"
}, qc = { class: "modal-head" }, Jc = {
	key: 0,
	class: "empty-state"
}, Yc = { class: "range-grid" }, Xc = ["max"], Zc = ["min", "max"], Qc = { class: "row space" }, $c = { class: "pill" }, el = {
	key: 0,
	class: "pill success"
}, tl = { class: "row modal-actions" }, nl = ["disabled"], rl = /* @__PURE__ */ pr({
	__name: "AudioTrimModal",
	setup(e) {
		let t = /* @__PURE__ */ P(null), n = /* @__PURE__ */ P(null), r = /* @__PURE__ */ P(0), i = /* @__PURE__ */ P(0), a = /* @__PURE__ */ P(0), o = /* @__PURE__ */ P([]), s = /* @__PURE__ */ P(!1), c = /* @__PURE__ */ P(!1);
		L(() => J.trimItem, async (e) => {
			if (!e) {
				n.value = null;
				return;
			}
			s.value = !0;
			try {
				let t = `/api/audio/${encodeURIComponent(J.trimBucket)}/${encodeURIComponent(e.saved_as)}`, s = await fetch(t);
				if (!s.ok) throw Error("Audio could not be loaded.");
				let c = new (window.AudioContext || window.webkitAudioContext)();
				n.value = await c.decodeAudioData(await s.arrayBuffer()), r.value = n.value.duration, i.value = 0, a.value = r.value, await c.close();
				try {
					let t = await vs(`/api/samples/${encodeURIComponent(J.trimBucket)}/${encodeURIComponent(e.saved_as)}/vad`, { method: "POST" });
					o.value = Array.isArray(t.segments) ? t.segments : [], o.value.length && (i.value = Math.max(0, Number(o.value[0].start || 0)), a.value = Math.min(r.value, Number(o.value[0].end || r.value)));
				} catch {
					o.value = [];
				}
				await _n(), d();
			} catch (e) {
				Z(e instanceof Error ? e.message : "Audio could not be loaded.", "error"), l();
			} finally {
				s.value = !1;
			}
		}, { immediate: !0 }), L([i, a], () => d());
		function l() {
			J.trimItem = null, n.value = null, o.value = [];
		}
		function u() {
			let e = o.value[0];
			e && (i.value = Number(e.start), a.value = Number(e.end));
		}
		function d() {
			let e = t.value, s = n.value;
			if (!e || !s || !r.value) return;
			let c = e.getBoundingClientRect();
			if (!c.width || !c.height) return;
			let l = window.devicePixelRatio || 1;
			e.width = Math.round(c.width * l), e.height = Math.round(c.height * l);
			let u = e.getContext("2d");
			if (!u) return;
			u.scale(l, l);
			let d = c.width, f = c.height, p = f / 2, m = s.getChannelData(0), h = Math.max(1, Math.floor(m.length / d));
			u.clearRect(0, 0, d, f), u.strokeStyle = "rgba(222, 218, 212, .24)", u.lineWidth = 1, u.beginPath();
			for (let e = 0; e < d; e += 1) {
				let t = 1, n = -1;
				for (let r = 0; r < h; r += 1) {
					let i = m[Math.floor(e) * h + r] || 0;
					t = Math.min(t, i), n = Math.max(n, i);
				}
				u.moveTo(e, p + t * p * .84), u.lineTo(e, p + n * p * .84);
			}
			u.stroke();
			let g = i.value / r.value * d, _ = a.value / r.value * d;
			u.fillStyle = "rgba(8, 8, 9, .66)", u.fillRect(0, 0, g, f), u.fillRect(_, 0, d - _, f), u.fillStyle = "rgba(255, 145, 52, .12)", u.fillRect(g, 0, _ - g, f), u.strokeStyle = "#ff9134", u.lineWidth = 2;
			for (let e of [g, _]) u.beginPath(), u.moveTo(e, 0), u.lineTo(e, f), u.stroke();
			u.strokeStyle = "rgba(68, 225, 165, .55)";
			for (let e of o.value) {
				let t = e.start / r.value * d;
				u.beginPath(), u.moveTo(t, 0), u.lineTo(t, f), u.stroke();
			}
		}
		function f() {
			let e = n.value;
			if (!e) return;
			let t = new (window.AudioContext || window.webkitAudioContext)(), r = t.createBufferSource();
			r.buffer = e, r.connect(t.destination), r.start(0, i.value, Math.max(.01, a.value - i.value)), r.onended = () => void t.close();
		}
		async function p() {
			let e = n.value;
			if (!e) throw Error("Audio is not loaded.");
			let t = Math.floor(i.value * e.sampleRate), r = Math.min(Math.floor(a.value * e.sampleRate), e.length), o = 16e3, s;
			if (e.sampleRate === o) s = e.getChannelData(0).slice(t, r);
			else {
				let n = Math.max(1, Math.floor((r - t) * o / e.sampleRate)), c = new OfflineAudioContext(1, n, o), l = c.createBufferSource();
				l.buffer = e, l.connect(c.destination), l.start(0, i.value, a.value - i.value), s = (await c.startRendering()).getChannelData(0);
			}
			let c = /* @__PURE__ */ new ArrayBuffer(44 + s.length * 2), l = new DataView(c);
			l.setUint32(0, 1380533830, !1), l.setUint32(4, 36 + s.length * 2, !0), l.setUint32(8, 1463899717, !1), l.setUint32(12, 1718449184, !1), l.setUint32(16, 16, !0), l.setUint16(20, 1, !0), l.setUint16(22, 1, !0), l.setUint32(24, o, !0), l.setUint32(28, o * 2, !0), l.setUint16(32, 2, !0), l.setUint16(34, 16, !0), l.setUint32(36, 1684108385, !1), l.setUint32(40, s.length * 2, !0);
			for (let e = 0; e < s.length; e += 1) l.setInt16(44 + e * 2, Math.max(-32768, Math.min(32767, Math.round(s[e] * 32767))), !0);
			return new Blob([c], { type: "audio/wav" });
		}
		async function m() {
			let e = J.trimItem;
			if (e) {
				c.value = !0;
				try {
					let t = new FormData();
					t.append("file", await p(), "trimmed.wav"), t.append("bucket", J.trimBucket), t.append("source_file", e.saved_as), t.append("start_time", i.value.toFixed(3)), t.append("end_time", a.value.toFixed(3));
					let n = await vs("/api/samples/trim", {
						method: "POST",
						body: t
					});
					l(), await Ys(!0), Z(n.message || "Trimmed sample saved.");
				} catch (e) {
					Z(e instanceof Error ? e.message : "Trim failed.", "error");
				} finally {
					c.value = !1;
				}
			}
		}
		function h() {
			J.trimItem && d();
		}
		return window.addEventListener("resize", h), jr(() => window.removeEventListener("resize", h)), (e, n) => (B(), oa(Yn, { to: "body" }, [F(J).trimItem ? (B(), V("div", {
			key: 0,
			class: "modal-backdrop",
			onClick: cs(l, ["self"])
		}, [H("section", Kc, [
			H("header", qc, [H("div", null, [n[2] ||= H("span", { class: "eyebrow" }, "Audio editor", -1), H("h2", null, "Trim " + A(F(J).trimItem.saved_as), 1)]), H("button", {
				type: "button",
				class: "button ghost",
				onClick: l
			}, "Close")]),
			n[3] ||= H("p", { class: "muted" }, "Keep the spoken wake phrase and remove excess silence or noise. VAD markers appear in green.", -1),
			s.value ? (B(), V("div", Jc, "Loading waveform…")) : (B(), V(z, { key: 1 }, [
				H("canvas", {
					ref_key: "canvas",
					ref: t,
					class: "waveform"
				}, null, 512),
				H("div", Yc, [H("label", null, [H("span", null, "Start · " + A(i.value.toFixed(2)) + "s", 1), I(H("input", {
					"onUpdate:modelValue": n[0] ||= (e) => i.value = e,
					type: "range",
					min: "0",
					max: Math.max(0, a.value - .01),
					step: ".01"
				}, null, 8, Xc), [[
					$o,
					i.value,
					void 0,
					{ number: !0 }
				]])]), H("label", null, [H("span", null, "End · " + A(a.value.toFixed(2)) + "s", 1), I(H("input", {
					"onUpdate:modelValue": n[1] ||= (e) => a.value = e,
					type: "range",
					min: Math.min(r.value, i.value + .01),
					max: r.value,
					step: ".01"
				}, null, 8, Zc), [[
					$o,
					a.value,
					void 0,
					{ number: !0 }
				]])])]),
				H("div", Qc, [H("span", $c, "Selection " + A(Math.max(0, a.value - i.value).toFixed(2)) + "s", 1), o.value.length ? (B(), V("span", el, A(o.value.length) + " speech segment" + A(o.value.length === 1 ? "" : "s"), 1)) : G("", !0)]),
				H("div", tl, [
					H("button", {
						type: "button",
						onClick: f
					}, "Play selection"),
					o.value.length ? (B(), V("button", {
						key: 0,
						type: "button",
						onClick: u
					}, "Select first VAD")) : G("", !0),
					H("button", {
						type: "button",
						class: "button primary",
						disabled: c.value,
						onClick: m
					}, A(c.value ? "Saving…" : "Save trim"), 9, nl)
				])
			], 64))
		])])) : G("", !0)]));
	}
}), il = {
	class: "ui-icon",
	viewBox: "0 0 24 24",
	width: "17",
	height: "17",
	fill: "none",
	stroke: "currentColor",
	"stroke-width": "1.6",
	"stroke-linecap": "round",
	"stroke-linejoin": "round",
	"aria-hidden": "true"
}, al = {
	key: 0,
	d: "m3 10 9-7 9 7v10H3V10Zm6 10v-7h6v7"
}, ol = {
	key: 1,
	d: "M4 9v6m4-10v14m4-17v20m4-17v14m4-10v6"
}, sl = {
	key: 2,
	d: "M12 5v14M5 12h14"
}, cl = {
	key: 3,
	d: "M20 12H4m7-7-7 7 7 7"
}, ll = {
	key: 4,
	d: "M4 12h16m-7-7 7 7-7 7"
}, ul = {
	key: 5,
	d: "M20 7v5h-5M4 17v-5h5m-4-5a8 8 0 0 1 13-3l2 3M4 17l2 3a8 8 0 0 0 13-3"
}, dl = {
	key: 6,
	d: "M2 12h4l3-9 6 18 3-9h4"
}, fl = {
	key: 7,
	d: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"
}, pl = {
	key: 8,
	d: "M14 3h7v7m0-7-11 11M9 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4"
}, ml = {
	key: 9,
	d: "M3 7V5a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z"
}, hl = {
	key: 12,
	d: "m3 4-2 12v5h22v-5L21 4H3Zm-2 12h7l2 3h4l2-3h7"
}, gl = {
	key: 13,
	d: "M3 3v6h6M3 9a9 9 0 1 1-1 7M12 7v5l4 2"
}, _l = {
	key: 15,
	d: "m10 13 4-4m-6 6-2 2a4 4 0 0 1-6-6l5-5a4 4 0 0 1 6 0m2 2 2-2a4 4 0 0 1 6 6l-5 5a4 4 0 0 1-6 0"
}, vl = {
	key: 16,
	x: "4",
	y: "4",
	width: "16",
	height: "16",
	rx: "2"
}, yl = {
	key: 17,
	d: "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"
}, bl = {
	key: 19,
	cx: "12",
	cy: "12",
	r: "8"
}, $ = /* @__PURE__ */ pr({
	__name: "UiIcon",
	props: { name: {} },
	setup(e) {
		return (t, n) => (B(), V("svg", il, [e.name === "home" ? (B(), V("path", al)) : e.name === "wave" ? (B(), V("path", ol)) : e.name === "plus" ? (B(), V("path", sl)) : e.name === "back" ? (B(), V("path", cl)) : e.name === "next" ? (B(), V("path", ll)) : e.name === "refresh" ? (B(), V("path", ul)) : e.name === "activity" ? (B(), V("path", dl)) : e.name === "download" ? (B(), V("path", fl)) : e.name === "external" ? (B(), V("path", pl)) : e.name === "folder" ? (B(), V("path", ml)) : e.name === "file" ? (B(), V(z, { key: 10 }, [n[0] ||= H("path", { d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-6-6Z" }, null, -1), n[1] ||= H("path", { d: "M14 2v6h6M8 13h8M8 17h5" }, null, -1)], 64)) : e.name === "copy" ? (B(), V(z, { key: 11 }, [n[2] ||= H("rect", {
			x: "8",
			y: "8",
			width: "13",
			height: "13",
			rx: "2"
		}, null, -1), n[3] ||= H("path", { d: "M16 8V3H3v13h5" }, null, -1)], 64)) : e.name === "inbox" ? (B(), V("path", hl)) : e.name === "history" ? (B(), V("path", gl)) : e.name === "check" ? (B(), V(z, { key: 14 }, [n[4] ||= H("circle", {
			cx: "12",
			cy: "12",
			r: "9"
		}, null, -1), n[5] ||= H("path", { d: "m8 12 3 3 5-6" }, null, -1)], 64)) : e.name === "link" ? (B(), V("path", _l)) : e.name === "stop" ? (B(), V("rect", vl)) : e.name === "trash" ? (B(), V("path", yl)) : e.name === "settings" ? (B(), V(z, { key: 18 }, [
			n[6] ||= H("path", { d: "M4 6h16M4 12h16M4 18h16" }, null, -1),
			n[7] ||= H("circle", {
				cx: "8",
				cy: "6",
				r: "2"
			}, null, -1),
			n[8] ||= H("circle", {
				cx: "16",
				cy: "12",
				r: "2"
			}, null, -1),
			n[9] ||= H("circle", {
				cx: "10",
				cy: "18",
				r: "2"
			}, null, -1)
		], 64)) : (B(), V("circle", bl))]));
	}
}), xl = { class: "welcome-workspace" }, Sl = {
	key: 0,
	class: "welcome-intro"
}, Cl = {
	key: 1,
	class: "workspace-heading"
}, wl = ["disabled"], Tl = {
	key: 2,
	class: "welcome-tasks"
}, El = { class: "welcome-task" }, Dl = ["disabled"], Ol = { class: "welcome-task" }, kl = { class: "workspace-section-title" }, Al = { key: 0 }, jl = {
	key: 3,
	class: "panel empty-state",
	role: "status"
}, Ml = {
	key: 4,
	class: "panel empty-state"
}, Nl = { class: "workspace-word-icon" }, Pl = { class: "row" }, Fl = { class: "workspace-word-actions" }, Il = ["onClick"], Ll = { key: 0 }, Rl = {
	key: 5,
	class: "workspace-note"
}, zl = /* @__PURE__ */ pr({
	__name: "TrainerWelcome",
	props: { library: { type: Boolean } },
	emits: [
		"create",
		"open",
		"browse"
	],
	setup(e) {
		let t = K(() => J.wakeWordLibrary);
		function n(e) {
			return J.modelHistory.find((t) => t.safe_word === e.safe_word && t.is_current)?.summary || (e.published_run_id ? void 0 : e.latest_run?.summary);
		}
		function r(e) {
			return (n(e)?.models.find((e) => e.id === "micro"))?.metrics.filter((e) => ["Recall", "False accepts"].includes(e.label)).map((e) => `${e.label} ${e.value}`).join(" · ") || "";
		}
		return (i, a) => (B(), V("div", xl, [
			e.library ? (B(), V("header", Cl, [a[5] ||= H("div", null, [
				H("span", { class: "eyebrow" }, "Your library"),
				H("h2", null, "Wake words"),
				H("p", null, "Each phrase keeps its results, JSON links, recordings, and saved versions.")
			], -1), H("button", {
				type: "button",
				class: "primary",
				disabled: F(J).training.running,
				onClick: a[0] ||= (e) => i.$emit("create")
			}, [U($, { name: "plus" }), a[4] ||= W("New wake word", -1)], 8, wl)])) : (B(), V("header", Sl, [...a[3] ||= [
				H("span", { class: "eyebrow" }, "Wake Word Trainer", -1),
				H("h2", null, "What would you like to do?", -1),
				H("p", null, "Train a new phrase, or find the right version of one you already use.", -1)
			]])),
			e.library ? G("", !0) : (B(), V("div", Tl, [H("section", El, [
				U($, { name: "plus" }),
				a[7] ||= H("h3", null, "Train a new word", -1),
				a[8] ||= H("p", null, "Choose a phrase, add recordings, and create your first trained version.", -1),
				H("button", {
					type: "button",
					class: "primary",
					disabled: F(J).training.running,
					onClick: a[1] ||= (e) => i.$emit("create")
				}, [U($, { name: "next" }), a[6] ||= W("Create a wake word", -1)], 8, Dl)
			]), H("section", Ol, [
				U($, { name: "folder" }),
				a[10] ||= H("h3", null, "Use an existing word", -1),
				a[11] ||= H("p", null, "Review its results, choose a version, and get its bundle or ESPHome JSON.", -1),
				H("button", {
					type: "button",
					onClick: a[2] ||= (e) => i.$emit("browse")
				}, [U($, { name: "next" }), a[9] ||= W("Browse wake words", -1)])
			])])),
			H("div", kl, [a[12] ||= H("h3", null, "Your wake words", -1), F(J).libraryLoaded ? (B(), V("small", Al, A(t.value.length) + " saved " + A(t.value.length === 1 ? "word" : "words"), 1)) : G("", !0)]),
			F(J).libraryLoaded ? t.value.length ? G("", !0) : (B(), V("div", Ml, "Your first wake word will appear here with its recordings, models, and training history.")) : (B(), V("div", jl, "Loading saved wake words…")),
			(B(!0), V(z, null, R(t.value, (e) => (B(), V("article", {
				key: e.safe_word,
				class: "workspace-word-row"
			}, [
				H("div", Nl, [U($, { name: e.has_published_bundle ? "wave" : "file" }, null, 8, ["name"])]),
				H("div", null, [H("div", Pl, [H("h3", null, A(e.phrase), 1), H("span", { class: k(["pill", n(e)?.tone || ""]) }, A(n(e)?.overall || (e.has_published_bundle ? "Published · results unavailable" : "Draft")), 3)]), H("p", null, [W(A(e.run_count) + " saved " + A(e.run_count === 1 ? "run" : "runs") + " · " + A(e.personal_count || 0) + " recordings", 1), e.dataset_size_bytes == null ? G("", !0) : (B(), V(z, { key: 0 }, [W(" · " + A(F(Hc)(e.dataset_size_bytes)) + " retained", 1)], 64))])]),
				H("div", Fl, [H("button", {
					type: "button",
					onClick: (t) => i.$emit("open", e)
				}, [U($, { name: "external" }), a[13] ||= W("Open word", -1)], 8, Il), r(e) ? (B(), V("small", Ll, "MicroWakeWord · " + A(r(e)), 1)) : G("", !0)])
			]))), 128)),
			F(J).training.running ? (B(), V("p", Rl, "A training run is in progress. You can open words and use their existing JSON links.")) : G("", !0)
		]));
	}
}), Bl = {
	class: "community-view",
	"aria-labelledby": "community-title"
}, Vl = { class: "workspace-heading" }, Hl = {
	key: 0,
	role: "alert",
	class: "community-error"
}, Ul = {
	key: 1,
	role: "status",
	class: "community-notice"
}, Wl = {
	key: 2,
	class: "loading-panel",
	role: "status"
}, Gl = { class: "community-stats" }, Kl = { class: "community-stat-word" }, ql = { class: "community-columns" }, Jl = { class: "community-panel" }, Yl = { class: "row" }, Xl = {
	key: 0,
	class: "pill success"
}, Zl = { key: 0 }, Ql = { key: 1 }, $l = { class: "row community-actions" }, eu = ["disabled"], tu = ["disabled"], nu = ["disabled"], ru = {
	key: 2,
	class: "community-signin"
}, iu = { class: "row" }, au = { class: "community-code" }, ou = {
	class: "button primary",
	href: "https://github.com/login/device",
	target: "_blank",
	rel: "noopener noreferrer"
}, su = ["disabled"], cu = { class: "community-panel" }, lu = { class: "row" }, uu = { class: "community-field" }, du = ["disabled"], fu = { class: "row community-actions" }, pu = ["disabled"], mu = { class: "community-panel community-runtime" }, hu = { role: "status" }, gu = {
	key: 0,
	class: "muted"
}, _u = ["value"], vu = { class: "community-controls" }, yu = ["disabled"], bu = ["disabled"], xu = ["disabled"], Su = { class: "community-panel" }, Cu = { class: "community-section-heading" }, wu = ["disabled"], Tu = {
	key: 0,
	class: "muted"
}, Eu = { class: "community-panel" }, Du = {
	key: 0,
	class: "community-history"
}, Ou = ["href"], ku = {
	key: 1,
	class: "community-empty"
}, Au = {
	key: 0,
	class: "row"
}, ju = {
	key: 1,
	class: "muted"
}, Mu = { class: "community-cleanup-size" }, Nu = { class: "row community-actions" }, Pu = ["disabled"], Fu = ["disabled"], Iu = { class: "row" }, Lu = /*@__PURE__*/ pr({
	__name: "CommunityTraining",
	emits: ["pocket"],
	setup(e, { emit: t }) {
		let n = t, r = /* @__PURE__ */ P(null), i = /* @__PURE__ */ P(""), a = /* @__PURE__ */ P(""), o = /* @__PURE__ */ P(""), s = /* @__PURE__ */ P(!1), c = /* @__PURE__ */ P(""), l = /* @__PURE__ */ P(!1), u = /* @__PURE__ */ P(!1), d = /* @__PURE__ */ P(!1), f = /* @__PURE__ */ P(!1), p = /* @__PURE__ */ P(null), m = /* @__PURE__ */ P(null), h = /* @__PURE__ */ P(!1), g, _ = !1, v = 0, y = K(() => r.value ? r.value.running ? r.value.config.enabled ? "Contributing" : "Finishing current job" : r.value.stage === "needs_attention" ? "Needs attention" : r.value.config.enabled ? "Waiting for work" : "Paused" : "Connecting"), b = K(() => (r.value?.storage.reclaimable_bytes || 0) + (u.value && r.value?.storage.unfinished_bytes || 0)), x = K(() => {
			let e = r.value?.progress?.percent;
			return typeof e == "number" && Number.isFinite(e) ? Math.max(0, Math.min(100, e)) : null;
		});
		function S(e) {
			if (!e) return "0 B";
			let t = [
				"B",
				"KiB",
				"MiB",
				"GiB",
				"TiB"
			], n = Math.min(4, Math.floor(Math.log(e) / Math.log(1024)));
			return `${(e / 1024 ** n).toFixed(+(n > 1))} ${t[n]}`;
		}
		function C(e) {
			return e ? new Date(e).toLocaleString() : "";
		}
		function w(e) {
			r.value = e, l.value || (c.value = e.config.worker_name);
		}
		async function ee(e = !1) {
			let t = v;
			try {
				let n = await q(`/api/community/status${e ? "?storage=true" : ""}`);
				!_ && t === v && (w(n), a.value = "");
			} catch (e) {
				_ || (a.value = e instanceof Error ? e.message : "Worker status is unavailable.");
			}
		}
		async function te() {
			await ee(), _ || (g = setTimeout(() => void te(), 2500));
		}
		async function T(e, t = {}) {
			v += 1, s.value = !0, i.value = "", o.value = "";
			try {
				let n = await ys(`/api/community/${e}`, t);
				if (_) return;
				e === "settings" && (l.value = !1), e === "cleanup" && (o.value = `Removed ${n.result?.removed_jobs || 0} community job folders and reclaimed ${S(n.result?.reclaimed_bytes || 0)}.`, d.value = !1), e === "connect" && (h.value = !1), w(n);
			} catch (e) {
				_ || (i.value = e instanceof Error ? e.message : "The operation could not finish.");
			} finally {
				s.value = !1;
			}
		}
		async function E() {
			l.value && (await T("settings", { worker_name: c.value }), i.value) || await T("enable");
		}
		async function ne() {
			s.value = !0, i.value = "";
			try {
				await ee(!0), d.value = !a.value;
			} finally {
				s.value = !1;
			}
		}
		async function D() {
			try {
				await navigator.clipboard.writeText(r.value?.auth.user_code || ""), h.value = !0;
			} catch {
				i.value = "Select the code and copy it into GitHub.";
			}
		}
		return L(d, async (e) => {
			await _n(), e ? p.value?.showModal() : p.value?.close();
		}), L(f, async (e) => {
			await _n(), e ? m.value?.showModal() : m.value?.close();
		}), Or(() => void te()), jr(() => {
			_ = !0, g && clearTimeout(g);
		}), (e, t) => (B(), V("section", Bl, [
			H("header", Vl, [t[19] ||= H("div", null, [
				H("span", { class: "eyebrow" }, "Train together"),
				H("h2", { id: "community-title" }, "Community training"),
				H("p", null, "Put this trainer to work on requested wake words. Your personal words keep their own workspace.")
			], -1), H("span", { class: k(["pill", r.value?.running ? "success" : r.value?.stage === "needs_attention" ? "warning" : ""]) }, A(y.value), 3)]),
			i.value || a.value ? (B(), V("p", Hl, A(i.value || a.value), 1)) : G("", !0),
			o.value ? (B(), V("p", Ul, A(o.value), 1)) : G("", !0),
			r.value ? (B(), V(z, { key: 3 }, [
				H("div", Gl, [
					H("article", null, [
						t[20] ||= H("span", { class: "eyebrow" }, "Your contributions here", -1),
						H("strong", null, A(r.value.completed_words.toLocaleString()), 1),
						t[21] ||= H("span", null, "words trained & published", -1),
						t[22] ||= H("small", null, "Count stays after cleanup.", -1)
					]),
					H("article", null, [
						t[23] ||= H("span", { class: "eyebrow" }, "Current work", -1),
						H("strong", Kl, A(r.value.active?.phrase || (r.value.config.enabled ? "Listening for requests" : "Taking a break")), 1),
						H("span", null, A(r.value.active ? `Request #${r.value.active.issue}` : "One training job at a time"), 1),
						t[24] ||= H("small", null, "Shared queue with Mac and NVIDIA workers.", -1)
					]),
					H("article", null, [
						t[25] ||= H("span", { class: "eyebrow" }, "Space you can reclaim", -1),
						H("strong", null, A(S(r.value.storage.reclaimable_bytes)), 1),
						H("span", null, "from " + A(r.value.storage.completed_jobs) + " published jobs", 1),
						t[26] ||= H("small", null, "Shared downloads stay available.", -1)
					])
				]),
				H("div", ql, [H("section", Jl, [
					H("div", Yl, [
						U($, { name: "link" }),
						t[27] ||= H("h3", null, "GitHub connection", -1),
						r.value.can_write ? (B(), V("span", Xl, "Ready")) : G("", !0)
					]),
					r.value.account ? (B(), V("p", Zl, [
						t[28] ||= W("Connected as ", -1),
						H("strong", null, A(r.value.account), 1),
						t[29] ||= W(".", -1)
					])) : (B(), V("p", Ql, "Connect the account you want to publish community models with.")),
					t[32] ||= H("p", { class: "muted" }, [
						W("Your account needs collaborator write access to "),
						H("a", {
							href: "https://github.com/TaterTotterson/Tater-Wake-Words",
							target: "_blank",
							rel: "noopener noreferrer"
						}, "Tater-Wake-Words"),
						W(". Sign-in alone does not grant access.")
					], -1),
					H("div", $l, [
						H("button", {
							type: "button",
							disabled: s.value || r.value.auth.busy || r.value.running,
							onClick: t[0] ||= (e) => T("connect")
						}, A(r.value.account ? "Reconnect GitHub" : "Connect GitHub"), 9, eu),
						H("button", {
							type: "button",
							disabled: s.value || r.value.auth.busy || r.value.running,
							onClick: t[1] ||= (e) => T("check")
						}, "Check access", 8, tu),
						r.value.account ? (B(), V("button", {
							key: 0,
							type: "button",
							disabled: s.value || r.value.auth.busy || r.value.running || r.value.config.enabled,
							onClick: t[2] ||= (e) => T("disconnect")
						}, "Disconnect", 8, nu)) : G("", !0)
					]),
					r.value.auth.user_code ? (B(), V("div", ru, [
						t[31] ||= H("p", null, "Enter this code on GitHub:", -1),
						H("div", iu, [H("strong", au, A(r.value.auth.user_code), 1), H("button", {
							type: "button",
							onClick: D
						}, A(h.value ? "Copied" : "Copy code"), 1)]),
						H("a", ou, [t[30] ||= W("Open GitHub sign-in", -1), U($, { name: "external" })])
					])) : G("", !0),
					r.value.auth.message ? (B(), V("p", {
						key: 3,
						role: "status",
						class: k({ "community-error": r.value.auth.error })
					}, A(r.value.auth.message), 3)) : G("", !0),
					r.value.auth.busy ? (B(), V("button", {
						key: 4,
						type: "button",
						disabled: s.value,
						onClick: t[3] ||= (e) => T("cancel_auth")
					}, "Cancel sign-in", 8, su)) : G("", !0)
				]), H("section", cu, [
					H("div", lu, [U($, { name: "settings" }), t[33] ||= H("h3", null, "Worker settings", -1)]),
					H("label", uu, [t[34] ||= W("Worker name", -1), I(H("input", {
						"onUpdate:modelValue": t[4] ||= (e) => c.value = e,
						maxlength: "64",
						disabled: r.value.running || s.value,
						onInput: t[5] ||= (e) => l.value = !0
					}, null, 40, du), [[$o, c.value]])]),
					t[35] ||= H("div", { class: "community-field" }, [
						H("span", null, "Voice generation"),
						H("strong", null, "Qwen + Pocket + Piper"),
						H("small", { class: "muted" }, "The same TTS setup is required for V11 community words on every trainer.")
					], -1),
					t[36] ||= H("p", { class: "muted" }, "50,000 samples per word with 50% child, 10% teen, and 40% adult voices. Finished models go to V11.", -1),
					H("div", fu, [H("button", {
						type: "button",
						disabled: !l.value || s.value || r.value.running,
						onClick: t[6] ||= (e) => T("settings", { worker_name: c.value })
					}, "Save settings", 8, pu), H("button", {
						type: "button",
						onClick: t[7] ||= (e) => n("pocket")
					}, "Pocket setup")])
				])]),
				H("section", mu, [
					H("div", null, [
						t[37] ||= H("span", { class: "eyebrow" }, "Worker activity", -1),
						H("h3", null, A(r.value.active ? `Training “${r.value.active.phrase}”` : y.value), 1),
						H("p", hu, A(r.value.message), 1),
						r.value.progress?.label ? (B(), V("p", gu, [W(A(r.value.progress.label), 1), x.value === null ? G("", !0) : (B(), V(z, { key: 0 }, [W(" · " + A(x.value.toFixed(1)) + "%", 1)], 64))])) : G("", !0),
						r.value.running ? (B(), V("progress", {
							key: 1,
							value: x.value === null ? void 0 : x.value,
							max: "100",
							"aria-label": "Current community training stage"
						}, null, 8, _u)) : G("", !0)
					]),
					H("div", vu, [
						!r.value.config.enabled && !r.value.running ? (B(), V("button", {
							key: 0,
							type: "button",
							class: "primary",
							disabled: s.value || r.value.auth.busy,
							onClick: E
						}, "Enable worker", 8, yu)) : G("", !0),
						r.value.config.enabled ? (B(), V("button", {
							key: 1,
							type: "button",
							disabled: s.value,
							onClick: t[8] ||= (e) => T("pause")
						}, A(r.value.running ? "Pause after current job" : "Pause worker"), 9, bu)) : G("", !0),
						r.value.running ? (B(), V("button", {
							key: 2,
							type: "button",
							class: "danger",
							disabled: s.value,
							onClick: t[9] ||= (e) => T("stop")
						}, "Stop now", 8, xu)) : G("", !0),
						H("button", {
							type: "button",
							onClick: t[10] ||= (e) => f.value = !0
						}, "View worker log")
					]),
					t[38] ||= H("small", null, "Continues while this app’s server is running, even when the browser tab closes. An enabled worker resumes after the trainer restarts.", -1)
				]),
				H("section", Su, [
					H("div", Cu, [t[40] ||= H("div", null, [H("h3", null, "Community storage"), H("p", null, "Remove generated speech, features, checkpoints, and local job results when you take a break.")], -1), H("button", {
						type: "button",
						disabled: s.value || r.value.config.enabled || r.value.running,
						onClick: ne
					}, [U($, { name: "trash" }), t[39] ||= W("Clean up job data", -1)], 8, wu)]),
					t[41] ||= H("p", { class: "muted" }, "Keeps reusable datasets, voice models, runtimes, your GitHub connection, contribution history, and catalog recovery files. Personal wake words are stored separately.", -1),
					r.value.config.enabled || r.value.running ? (B(), V("p", Tu, "Pause the worker and let it finish, or stop it, to clean up.")) : G("", !0)
				]),
				H("section", Eu, [
					t[42] ||= H("h3", null, "Recent contributions", -1),
					t[43] ||= H("p", { class: "muted" }, "Words successfully trained and published by this trainer.", -1),
					r.value.recent.length ? (B(), V("div", Du, [(B(!0), V(z, null, R(r.value.recent, (e) => (B(), V("a", {
						key: e.issue,
						href: `https://github.com/TaterTotterson/Tater-Wake-Words/issues/${e.issue}`,
						target: "_blank",
						rel: "noopener noreferrer"
					}, [H("span", null, [H("strong", null, A(e.phrase), 1), H("small", null, "#" + A(e.issue) + " · " + A(e.account), 1)]), H("span", null, [W(A(C(e.finished_at)), 1), U($, { name: "external" })])], 8, Ou))), 128))])) : (B(), V("p", ku, "Your first completed word will appear here."))
				])
			], 64)) : (B(), V("div", Wl, "Loading community worker…")),
			H("dialog", {
				ref_key: "cleanupDialog",
				ref: p,
				class: "community-dialog",
				"aria-labelledby": "community-cleanup-title",
				onClose: t[14] ||= (e) => d.value = !1,
				onCancel: t[15] ||= (e) => d.value = !1
			}, [r.value ? (B(), V(z, { key: 0 }, [
				t[44] ||= H("h3", { id: "community-cleanup-title" }, "Reclaim community job space", -1),
				H("p", null, "Remove data for " + A(r.value.storage.completed_jobs) + " published jobs. Your contribution count and reusable downloads stay.", 1),
				r.value.storage.unfinished_jobs ? (B(), V("label", Au, [I(H("input", {
					"onUpdate:modelValue": t[11] ||= (e) => u.value = e,
					type: "checkbox"
				}, null, 512), [[es, u.value]]), W("Also discard " + A(r.value.storage.unfinished_jobs) + " unfinished jobs (" + A(S(r.value.storage.unfinished_bytes)) + ")", 1)])) : G("", !0),
				u.value ? (B(), V("p", ju, "Discarded jobs will need to generate their training data again. Any catalog upload waiting for recovery is kept.")) : G("", !0),
				H("strong", Mu, A(S(b.value)) + " to reclaim", 1),
				H("div", Nu, [H("button", {
					type: "button",
					disabled: s.value,
					onClick: t[12] ||= (e) => d.value = !1
				}, "Cancel", 8, Pu), H("button", {
					type: "button",
					class: "primary",
					disabled: s.value,
					onClick: t[13] ||= (e) => T("cleanup", { include_unfinished: u.value })
				}, A(s.value ? "Cleaning…" : "Reclaim space"), 9, Fu)])
			], 64)) : G("", !0)], 544),
			H("dialog", {
				ref_key: "logDialog",
				ref: m,
				class: "community-dialog community-log-dialog",
				"aria-labelledby": "community-log-title",
				onClose: t[17] ||= (e) => f.value = !1,
				onCancel: t[18] ||= (e) => f.value = !1
			}, [H("div", Iu, [t[45] ||= H("h3", { id: "community-log-title" }, "Community worker log", -1), H("button", {
				type: "button",
				onClick: t[16] ||= (e) => f.value = !1
			}, "Close")]), H("pre", null, A(r.value?.logs.join("\n") || "No community output yet."), 1)], 544)
		]));
	}
}), Ru = (e, t) => {
	let n = e.__vccOpts || e;
	for (let [e, r] of t) n[e] = r;
	return n;
}, zu = /*#__PURE__*/ Ru(Lu, [["__scopeId", "data-v-3f730e59"]]), Bu = {
	key: 0,
	class: "pocket-card",
	"aria-label": "Pocket voice setup"
}, Vu = { class: "pocket-description" }, Hu = { class: "row" }, Uu = { class: "row pocket-actions" }, Wu = { class: "pocket-steps" }, Gu = ["disabled"], Ku = {
	key: 0,
	class: "pocket-authorization"
}, qu = ["href"], Ju = { key: 0 }, Yu = { class: "pocket-code" }, Xu = ["disabled"], Zu = {
	class: "pocket-result",
	role: "status",
	"aria-live": "polite"
}, Qu = { key: 0 }, $u = { key: 1 }, ed = {
	key: 2,
	"aria-label": "Preparing Pocket voice cloning"
}, td = ["disabled"], nd = "https://huggingface.co/kyutai/pocket-tts", rd = /*#__PURE__*/ Ru(/* @__PURE__ */ pr({
	__name: "PocketSetupCard",
	props: {
		language: {},
		open: { type: Boolean },
		showBanner: { type: Boolean }
	},
	emits: ["update:open"],
	setup(e, { emit: t }) {
		let n = e, r = t, i = /* @__PURE__ */ P({
			stage: "not_ready",
			ready: !1,
			busy: !1
		}), a = /* @__PURE__ */ P(null), o = /* @__PURE__ */ P(!1), s = /* @__PURE__ */ P(!1), c = /* @__PURE__ */ P(""), l = /* @__PURE__ */ P(!1), u, d = !1;
		function f(e) {
			return `/api/pocket/${e}?language=${encodeURIComponent(n.language)}`;
		}
		async function p() {
			let e = n.language;
			try {
				let t = await q(f("status"));
				!d && e === n.language && (i.value = t, o.value = !0, c.value = "");
			} catch (e) {
				d || (c.value = e instanceof Error ? e.message : "Pocket status is unavailable.");
			}
		}
		async function m(e) {
			s.value = !0, c.value = "", e === "connect" && (l.value = !1);
			try {
				i.value = await ys(f(e));
			} catch (e) {
				c.value = e instanceof Error ? e.message : "Pocket setup could not start.";
			} finally {
				s.value = !1;
			}
		}
		async function h() {
			try {
				await navigator.clipboard.writeText(i.value.user_code || ""), l.value = !0;
			} catch {
				c.value = "Select the sign-in code above and copy it to Hugging Face.";
			}
		}
		return L(() => n.open, async (e) => {
			await _n(), e && !a.value?.open ? (a.value?.showModal(), p()) : e || a.value?.close();
		}), L(() => n.language, () => {
			o.value = !1, c.value = "", p();
		}), Or(() => {
			p(), u = setInterval(() => {
				p();
			}, 2e3), n.open && a.value?.showModal();
		}), jr(() => {
			d = !0, u && clearInterval(u);
		}), (t, n) => (B(), V(z, null, [e.showBanner && o.value && !i.value.ready ? (B(), V("section", Bu, [H("div", Vu, [H("div", Hu, [n[9] ||= H("strong", null, "Pocket voice agreement", -1), H("span", { class: k(["pill", i.value.ready ? "success" : "warning"]) }, A(i.value.ready ? "Ready on this trainer" : i.value.busy ? "Setup in progress" : "One-time setup required"), 3)]), H("p", null, A(i.value.ready ? "Pocket’s cloning model is downloaded and ready for your training." : "To include Pocket’s cloned voices, accept its agreement and connect your Hugging Face account."), 1)]), H("div", Uu, [H("a", {
			class: k(["button", i.value.ready ? "" : "primary"]),
			href: nd,
			target: "_blank",
			rel: "noopener noreferrer",
			onClick: n[0] ||= (e) => r("update:open", !0)
		}, [U($, { name: "external" }), n[10] ||= W("Open Pocket agreement", -1)], 2), H("button", {
			type: "button",
			onClick: n[1] ||= (e) => r("update:open", !0)
		}, A(i.value.ready ? "Pocket setup" : i.value.busy ? "View setup" : "Connect and download"), 1)])])) : G("", !0), H("dialog", {
			ref_key: "dialog",
			ref: a,
			class: "pocket-dialog",
			"aria-labelledby": "pocket-setup-title",
			onClose: n[7] ||= (e) => r("update:open", !1),
			onCancel: n[8] ||= (e) => r("update:open", !1)
		}, [
			H("header", null, [n[11] ||= H("div", null, [H("span", { class: "eyebrow" }, "One-time voice setup"), H("h2", { id: "pocket-setup-title" }, "Set up Pocket voices")], -1), H("button", {
				type: "button",
				onClick: n[2] ||= (e) => r("update:open", !1)
			}, "Close")]),
			n[24] ||= H("p", null, "The trainer handles sign-in and downloads. Approve the agreement and sign-in on Hugging Face’s website. You won’t need Terminal commands or access tokens.", -1),
			H("ol", Wu, [
				H("li", null, [
					n[13] ||= H("strong", null, "Accept Pocket’s agreement", -1),
					n[14] ||= H("p", null, [
						W("Sign in to Hugging Face and accept the conditions for "),
						H("b", null, "kyutai/pocket-tts"),
						W(".")
					], -1),
					H("a", {
						class: "button",
						href: nd,
						target: "_blank",
						rel: "noopener noreferrer"
					}, [U($, { name: "external" }), n[12] ||= W("Open Pocket agreement", -1)])
				]),
				H("li", null, [
					n[19] ||= H("strong", null, "Connect your account", -1),
					n[20] ||= H("p", null, "Use the same account that accepted the agreement.", -1),
					H("button", {
						type: "button",
						disabled: i.value.busy || s.value || i.value.local_access === !1,
						onClick: n[3] ||= (e) => m("connect")
					}, "Connect Hugging Face", 8, Gu),
					i.value.stage === "waiting" && i.value.verification_url ? (B(), V("div", Ku, [
						H("a", {
							class: "button primary",
							href: i.value.verification_url,
							target: "_blank",
							rel: "noopener noreferrer"
						}, [U($, { name: "external" }), n[15] ||= W("Open secure sign-in", -1)], 8, qu),
						i.value.user_code ? (B(), V("p", Ju, [
							n[16] ||= W("If asked for a code, enter ", -1),
							H("strong", Yu, A(i.value.user_code), 1),
							n[17] ||= W(". ", -1),
							H("button", {
								type: "button",
								onClick: h
							}, [U($, { name: "copy" }), W(A(l.value ? "Copied" : "Copy sign-in code"), 1)])
						])) : G("", !0),
						n[18] ||= H("small", null, "Return here after approving. The download starts automatically.", -1)
					])) : G("", !0)
				]),
				H("li", null, [
					n[22] ||= H("strong", null, "Download and verify", -1),
					n[23] ||= H("p", null, "Already connected, or just accepted the agreement? Check access and download the cloning model. Matching downloads are reused.", -1),
					H("button", {
						type: "button",
						disabled: i.value.busy || s.value || i.value.local_access === !1,
						onClick: n[4] ||= (e) => m("check")
					}, [U($, { name: "download" }), n[21] ||= W("Check and download", -1)], 8, Xu)
				])
			]),
			H("div", Zu, [
				i.value.ready ? (B(), V("strong", Qu, "✓ Pocket voice cloning is ready")) : G("", !0),
				H("p", null, A(c.value || i.value.message || "Accept the agreement, then connect your account."), 1),
				i.value.account ? (B(), V("small", $u, "Connected as " + A(i.value.account), 1)) : G("", !0),
				i.value.busy && i.value.stage !== "waiting" ? (B(), V("progress", ed)) : G("", !0)
			]),
			H("footer", null, [i.value.busy && i.value.local_access !== !1 ? (B(), V("button", {
				key: 0,
				type: "button",
				class: "danger",
				disabled: s.value,
				onClick: n[5] ||= (e) => m("cancel")
			}, "Cancel setup", 8, td)) : G("", !0), H("button", {
				type: "button",
				class: k(i.value.ready ? "primary" : ""),
				onClick: n[6] ||= (e) => r("update:open", !1)
			}, A(i.value.ready ? "Done" : "Close"), 3)])
		], 544)], 64));
	}
}), [["__scopeId", "data-v-c7e291d7"]]), id = { class: "workspace-heading" }, ad = { class: "row" }, od = {
	key: 0,
	class: "pill"
}, sd = ["disabled"], cd = { class: "version-toolbar" }, ld = { class: "row" }, ud = {
	key: 0,
	class: "row"
}, dd = {
	key: 0,
	value: ""
}, fd = ["value"], pd = { key: 1 }, md = { key: 0 }, hd = { key: 1 }, gd = { class: "row" }, _d = {
	key: 0,
	class: "pill success"
}, vd = ["disabled"], yd = { key: 0 }, bd = {
	class: "workspace-subnav",
	role: "tablist",
	"aria-label": "Wake word workspace"
}, xd = [
	"id",
	"aria-selected",
	"onClick"
], Sd = ["aria-labelledby"], Cd = { class: "json-link-grid" }, wd = { class: "row" }, Td = ["onClick"], Ed = ["href"], Dd = {
	key: 1,
	class: "workspace-note"
}, Od = { class: "panel results-panel" }, kd = { class: "workspace-section-title" }, Ad = { key: 0 }, jd = { key: 1 }, Md = {
	key: 0,
	class: "result-metrics"
}, Nd = { class: "row space" }, Pd = { class: "workspace-advanced" }, Fd = { class: "stack" }, Id = ["href"], Ld = {
	key: 0,
	class: "workspace-note"
}, Rd = {
	key: 1,
	class: "workspace-note"
}, zd = { class: "panel" }, Bd = { class: "workspace-section-title" }, Vd = { class: "pill" }, Hd = {
	key: 0,
	class: "empty-state"
}, Ud = {
	key: 0,
	class: "pill success"
}, Wd = {
	key: 1,
	class: "pill"
}, Gd = { key: 0 }, Kd = { class: "row" }, qd = ["onClick"], Jd = ["disabled", "onClick"], Yd = [
	"aria-label",
	"disabled",
	"onClick"
], Xd = {
	key: 0,
	class: "panel"
}, Zd = { class: "workspace-section-title" }, Qd = { class: "comparison-grid" }, $d = { class: "row" }, ef = { class: "pill" }, tf = ["onClick"], nf = {
	key: 2,
	class: "panel"
}, rf = { class: "workspace-section-title" }, af = ["disabled"], of = {
	key: 3,
	class: "panel"
}, sf = { class: "workspace-section-title" }, cf = ["disabled"], lf = /* @__PURE__ */ pr({
	__name: "WordWorkspace",
	props: { word: {} },
	emits: ["retrain", "recordings"],
	setup(e) {
		let t = e, n = /* @__PURE__ */ P("results"), r = /* @__PURE__ */ P(""), i = /* @__PURE__ */ P(""), a = K(() => J.modelHistory.filter((e) => e.safe_word === t.word.safe_word)), o = K(() => a.value.find((e) => e.is_current)), s = K(() => a.value.find((e) => e.run_id === r.value)), c = K(() => J.wakeWords.find((e) => e.key === t.word.safe_word)), l = K(() => s.value?.is_current ?? t.word.has_published_bundle), u = K(() => s.value?.summary), d = K(() => c.value?.wake_verifier), f = K(() => s.value ? g(s.value) : d.value ? [d.value] : []), p = K(() => s.value ? {
			bundle: s.value.json_url || "",
			esphome: s.value.esphome_json_url || ""
		} : {
			bundle: String(c.value?.json_url || c.value?.url || c.value?.jsonUrl || ""),
			esphome: String(c.value?.esphome_json_url || c.value?.esphomeJsonUrl || "")
		}), m = K(() => a.value.find((e) => e.run_id === i.value)), h = K(() => new Map([...g(o.value), ...g(m.value)].map((e) => [e.id, e.label])));
		function g(e) {
			let t = e?.summary?.models || [];
			return e?.wake_verifier ? [...t, e.wake_verifier] : t;
		}
		function _(e, t) {
			return g(e).find((e) => e.id === t);
		}
		L(() => t.word.safe_word, () => {
			r.value = "", n.value = "results", i.value = "";
		}, { immediate: !0 }), L(a, () => {
			(!r.value || !a.value.some((e) => e.run_id === r.value)) && (r.value = o.value?.run_id || (t.word.has_published_bundle ? "" : a.value[0]?.run_id || ""));
		}, { immediate: !0 });
		function v(e) {
			return e ? `v${e.version || a.value.length - a.value.indexOf(e)}` : "Current publication";
		}
		function y(e) {
			r.value = e.run_id, n.value = "results", i.value = "";
		}
		function b() {
			if (s.value) return s.value.artifact_urls || {};
			let e = c.value;
			if (!e) return {};
			let t = [
				["MicroWakeWord", String(e.model_url || "")],
				["openWakeWord", String(e.openwakeword_model_url || "")],
				["Wake boundary", String(e.wake_boundary_model_url || "")]
			];
			for (let [n, r] of Object.entries(e.nanowakeword_models || {})) t.push([`NanoWakeWord ${n.toUpperCase()}`, r]);
			return Object.fromEntries(t.filter(([, e]) => e));
		}
		return (t, d) => (B(), V(z, null, [
			H("button", {
				type: "button",
				class: "workspace-back",
				onClick: d[0] ||= (e) => F(J).activeView = "home"
			}, [U($, { name: "back" }), d[8] ||= W("Back to start", -1)]),
			H("header", id, [H("div", null, [d[9] ||= H("span", { class: "eyebrow" }, "Saved wake word", -1), H("div", ad, [H("h2", null, A(e.word.phrase), 1), e.word.language ? (B(), V("span", od, A(e.word.language), 1)) : G("", !0)])]), H("button", {
				type: "button",
				disabled: F(J).training.running || F(Y)("session"),
				onClick: d[1] ||= (n) => t.$emit("retrain", e.word)
			}, [U($, { name: "refresh" }), d[10] ||= W("Train a new version", -1)], 8, sd)]),
			H("div", cd, [H("div", null, [H("div", ld, [a.value.length > 1 ? (B(), V("label", ud, [d[11] ||= W("Viewing version", -1), I(H("select", {
				"onUpdate:modelValue": d[2] ||= (e) => r.value = e,
				"aria-label": "Viewing version"
			}, [!o.value && !r.value ? (B(), V("option", dd, "Current publication")) : G("", !0), (B(!0), V(z, null, R(a.value, (e) => (B(), V("option", {
				key: e.run_id,
				value: e.run_id
			}, A(v(e)) + A(e.is_current ? " · Current" : "") + A(e === a.value[0] ? " · Latest run" : ""), 9, fd))), 128))], 512), [[ns, r.value]])])) : (B(), V("strong", pd, A(s.value || e.word.has_published_bundle ? v(s.value) : "No saved version"), 1)), u.value ? (B(), V("span", {
				key: 2,
				class: k(["pill", u.value.tone])
			}, A(u.value.overall), 3)) : G("", !0)]), s.value ? (B(), V("small", md, "Trained " + A(F(Vc)(s.value.completed_at)) + " · " + A(s.value.run_kind === "boundary" ? "Boundary only" : "Model training"), 1)) : e.word.has_published_bundle ? (B(), V("small", hd, "Published JSON links")) : G("", !0)]), H("div", gd, [l.value ? (B(), V("span", _d, "Current publication")) : s.value ? (B(), V(z, { key: 1 }, [H("button", {
				type: "button",
				class: "primary",
				disabled: !s.value?.restorable || F(J).training.running || F(Y)("version-publish") || F(Y)("version-delete"),
				onClick: d[3] ||= (t) => s.value && F(pc)(e.word, s.value)
			}, [U($, { name: "check" }), W(A(F(Y)("version-publish") ? "Publishing…" : `Use ${v(s.value)} as current`), 1)], 8, vd), o.value || e.word.has_published_bundle ? (B(), V("small", yd, A(v(o.value)) + " is current", 1)) : G("", !0)], 64)) : G("", !0)])]),
			H("div", bd, [(B(!0), V(z, null, R([
				{
					id: "results",
					label: "Results & JSON"
				},
				{
					id: "versions",
					label: `Versions · ${a.value.length}`
				},
				{
					id: "recordings",
					label: "Recordings"
				},
				{
					id: "manage",
					label: "Manage"
				}
			], (e) => (B(), V("button", {
				id: `word-tab-${e.id}`,
				key: e.id,
				type: "button",
				role: "tab",
				"aria-controls": "word-panel",
				"aria-selected": n.value === e.id,
				onClick: (t) => n.value = e.id
			}, A(e.label), 9, xd))), 128))]),
			H("section", {
				id: "word-panel",
				role: "tabpanel",
				"aria-labelledby": `word-tab-${n.value}`,
				class: "stack"
			}, [n.value === "results" ? (B(), V(z, { key: 0 }, [
				H("div", Cd, [(B(!0), V(z, null, R([{
					key: "bundle",
					label: "Tater bundle JSON",
					description: "Use in Tater or the Home Assistant bridge.",
					url: p.value.bundle
				}, {
					key: "esphome",
					label: "ESPHome JSON",
					description: "Use in your ESPHome micro_wake_word setup.",
					url: p.value.esphome
				}], (e) => (B(), V("section", {
					key: e.key,
					class: "panel json-link-card"
				}, [
					H("h3", null, [U($, { name: "file" }), W(A(e.label), 1)]),
					H("p", null, A(e.description), 1),
					e.url ? (B(), V(z, { key: 0 }, [
						H("code", null, A(e.url), 1),
						H("div", wd, [H("button", {
							type: "button",
							class: "primary",
							onClick: (t) => F(yc)(e.url)
						}, [U($, { name: "copy" }), W("Copy " + A(e.key === "bundle" ? "bundle JSON URL" : "ESPHome URL"), 1)], 8, Td), H("a", {
							class: "button",
							href: e.url,
							target: "_blank",
							rel: "noreferrer"
						}, [U($, { name: "external" }), d[12] ||= W("View JSON", -1)], 8, Ed)]),
						H("small", null, A(s.value ? `${v(s.value)} · version-specific link` : "Current published link"), 1)
					], 64)) : (B(), V("p", Dd, A(e.key === "esphome" ? "No MicroWakeWord model was published in this version." : "No model was published by this run yet."), 1))
				]))), 128))]),
				H("section", Od, [H("header", kd, [H("div", null, [H("h3", null, "Training results" + A(s.value ? ` · ${v(s.value)}` : ""), 1), u.value ? (B(), V("p", Ad, A(u.value.message), 1)) : f.value.length ? G("", !0) : (B(), V("p", jd, "Quality results are unavailable for this publication."))]), u.value ? (B(), V("span", {
					key: 0,
					class: k(["pill", u.value.tone])
				}, A(u.value.overall), 3)) : G("", !0)]), (B(!0), V(z, null, R(f.value, (e) => (B(), V("article", {
					key: e.id,
					class: "result-model"
				}, [H("header", null, [H("div", null, [H("h3", null, A(e.label), 1), H("p", null, A(e.message), 1)]), H("span", { class: k(["pill", e.tone]) }, A(e.rating), 3)]), e.metrics.length ? (B(), V("dl", Md, [(B(!0), V(z, null, R(e.metrics, (e) => (B(), V("div", { key: e.label }, [H("dt", null, A(e.label), 1), H("dd", null, A(e.value), 1)]))), 128))])) : G("", !0)]))), 128))]),
				H("div", Nd, [H("small", null, A(a.value.length) + " saved runs · earlier results and JSON links are retained", 1), H("button", {
					type: "button",
					onClick: d[4] ||= (e) => n.value = "versions"
				}, [U($, { name: "history" }), d[13] ||= W("View version history", -1)])]),
				H("details", Pd, [d[14] ||= H("summary", null, "Raw model files & technical details", -1), H("div", Fd, [
					(B(!0), V(z, null, R(b(), (e, t) => (B(), V("div", {
						key: t,
						class: "row space"
					}, [H("span", null, A(t), 1), H("a", {
						href: e,
						target: "_blank",
						rel: "noreferrer"
					}, A(String(t).endsWith(".json") ? "View artifact" : "Download model"), 9, Id)]))), 128)),
					!s.value && c.value?.wake_boundary_available ? (B(), V("p", Ld, "Wake boundary model · wake boundary · threshold " + A(c.value.wake_boundary_threshold), 1)) : G("", !0),
					s.value && !s.value.restorable ? (B(), V("p", Rd, "This run did not publish a usable model. Its recorded results remain in history.")) : G("", !0)
				])])
			], 64)) : n.value === "versions" ? (B(), V(z, { key: 1 }, [H("section", zd, [
				H("header", Bd, [d[15] ||= H("div", null, [H("h3", null, "Saved versions"), H("p", null, "Open a version to see its results and JSON links.")], -1), H("span", Vd, A(a.value.length) + " retained", 1)]),
				a.value.length ? G("", !0) : (B(), V("div", Hd, "No saved versions yet.")),
				(B(!0), V(z, null, R(a.value, (t) => (B(), V("article", {
					key: t.run_id,
					class: "workspace-version-row"
				}, [
					H("div", null, [H("strong", null, A(v(t)), 1), t.is_current ? (B(), V("span", Ud, "Current")) : t === a.value[0] ? (B(), V("span", Wd, "Latest run")) : G("", !0)]),
					H("div", null, [H("strong", null, A(F(Vc)(t.completed_at)), 1), H("small", null, A(t.run_kind === "boundary" ? "Boundary only" : t.selected_models?.join(" + ")), 1)]),
					H("div", null, [H("span", { class: k(["pill", t.summary?.tone || ""]) }, A(t.summary?.overall || "Results unavailable"), 3), t.restorable ? G("", !0) : (B(), V("small", Gd, "No usable published model"))]),
					H("div", Kd, [
						H("button", {
							type: "button",
							onClick: (e) => y(t)
						}, "View results", 8, qd),
						H("button", {
							type: "button",
							disabled: !o.value || o.value.run_id === t.run_id,
							onClick: (e) => i.value = t.run_id
						}, "Compare", 8, Jd),
						t.is_current ? G("", !0) : (B(), V("button", {
							key: 0,
							type: "button",
							class: "danger",
							"aria-label": `Delete ${v(t)}`,
							disabled: F(J).training.running || F(Y)("version-delete") || F(Y)("version-publish"),
							onClick: (n) => F(mc)(e.word, t)
						}, "Delete", 8, Yd))
					])
				]))), 128))
			]), m.value ? (B(), V("section", Xd, [H("header", Zd, [d[16] ||= H("div", null, [H("h3", null, "Compare with current"), H("p", null, "Training datasets can change between runs. Compare matching metrics with that context.")], -1), H("button", {
				type: "button",
				onClick: d[5] ||= (e) => i.value = ""
			}, "Close comparison")]), H("div", Qd, [(B(!0), V(z, null, R([o.value, m.value].filter(Boolean), (e) => (B(), V("article", { key: e.run_id }, [
				H("header", $d, [H("h3", null, A(v(e)), 1), H("span", ef, A(e?.is_current ? "Current" : "Comparing"), 1)]),
				(B(!0), V(z, null, R(h.value, ([t, n]) => (B(), V("div", {
					key: t,
					class: "comparison-model"
				}, [
					H("h3", null, A(n), 1),
					H("p", null, A(_(e, t)?.rating || "Results unavailable"), 1),
					H("dl", null, [(B(!0), V(z, null, R(_(e, t)?.metrics || [], (e) => (B(), V("div", { key: e.label }, [H("dt", null, A(e.label), 1), H("dd", null, A(e.value), 1)]))), 128))])
				]))), 128)),
				e && !e.is_current ? (B(), V("button", {
					key: 0,
					type: "button",
					onClick: (t) => y(e)
				}, "View " + A(v(e)), 9, tf)) : G("", !0)
			]))), 128))])])) : G("", !0)], 64)) : n.value === "recordings" ? (B(), V("section", nf, [H("header", rf, [H("div", null, [H("h3", null, "Recordings for “" + A(e.word.phrase) + "”", 1), H("p", null, A(e.word.personal_count || 0) + " personal recordings · " + A(e.word.negative_count || 0) + " reviewed negatives", 1)]), H("button", {
				type: "button",
				disabled: F(J).training.running && F(J).session.safe_word !== e.word.safe_word,
				onClick: d[6] ||= (n) => t.$emit("recordings", e.word)
			}, [U($, { name: "plus" }), d[17] ||= W("Manage recordings", -1)], 8, af)]), d[18] ||= H("p", { class: "workspace-note" }, "Review, upload, trim, or restore recordings in the sample manager. Existing versions keep their original models and results.", -1)])) : n.value === "manage" ? (B(), V("section", of, [H("header", sf, [d[19] ||= H("div", null, [H("h3", null, "Permanent deletion"), H("p", null, "Remove this word, its recordings, and all saved versions from the Trainer.")], -1), H("button", {
				type: "button",
				class: "danger",
				disabled: F(J).training.running || F(Y)("word-delete") || F(Y)("version-delete") || F(Y)("version-publish"),
				onClick: d[7] ||= (t) => F(hc)(e.word)
			}, A(F(Y)("word-delete") ? "Deleting…" : "Delete wake word"), 9, cf)])])) : G("", !0)], 8, Sd)
		], 64));
	}
}), uf = { class: "app-shell trainer-shell" }, df = { class: "workspace-topbar" }, ff = { class: "workspace-brand" }, pf = { class: "local-trainer-status" }, mf = ["title"], hf = {
	class: "workspace-nav",
	"aria-label": "Trainer areas"
}, gf = ["aria-current", "onClick"], _f = {
	key: 0,
	class: "nav-count"
}, vf = ["aria-current"], yf = { class: "workspace-more" }, bf = {
	key: 0,
	class: "training-status-strip"
}, xf = { class: "row" }, Sf = { class: "main-content workspace-main" }, Cf = {
	key: 0,
	class: "loading-panel",
	role: "status"
}, wf = { class: "workspace-heading" }, Tf = { class: "eyebrow" }, Ef = {
	key: 0,
	class: "pill"
}, Df = {
	class: "wizard-steps",
	"aria-label": "Setup progress"
}, Of = [
	"aria-current",
	"disabled",
	"onClick"
], kf = { class: "workspace-heading" }, Af = { class: "training-workspace-grid" }, jf = { class: "panel training-stages-panel" }, Mf = { class: "workspace-section-title" }, Nf = { key: 0 }, Pf = { key: 1 }, Ff = {
	key: 0,
	class: "accepted-speech-progress"
}, If = { class: "accepted-speech-heading" }, Lf = ["aria-valuenow", "aria-valuemax"], Rf = { class: "console-progress-head" }, zf = ["aria-valuenow"], Bf = {
	key: 0,
	class: "console-progress-facts"
}, Vf = {
	key: 2,
	class: "training-stage-list",
	"aria-label": "Overall training stages"
}, Hf = ["aria-current"], Uf = { key: 0 }, Wf = { key: 1 }, Gf = { class: "stack" }, Kf = { class: "panel" }, qf = { class: "training-run-summary" }, Jf = { key: 0 }, Yf = {
	key: 0,
	class: "training-summary-card"
}, Xf = { class: "training-summary-grid" }, Zf = {
	key: 0,
	class: "summary-metrics"
}, Qf = { class: "wizard-actions" }, $f = ["disabled"], ep = ["disabled"], tp = {
	key: 2,
	class: "workspace-note"
}, np = {
	key: 0,
	class: "panel"
}, rp = { class: "panel-head" }, ip = { class: "form-grid phrase-form" }, ap = { class: "field wide" }, op = ["disabled"], sp = { class: "field" }, cp = ["disabled"], lp = ["value"], up = {
	key: 0,
	class: "field"
}, dp = ["disabled"], fp = ["value"], pp = { class: "field" }, mp = ["disabled"], hp = ["disabled"], gp = ["disabled"], _p = ["disabled"], vp = {
	key: 0,
	class: "workspace-note"
}, yp = { class: "row form-actions" }, bp = ["disabled"], xp = ["disabled"], Sp = ["disabled"], Cp = {
	key: 1,
	class: "panel"
}, wp = { class: "panel-head" }, Tp = { class: "stats" }, Ep = { class: "model-picker" }, Dp = {
	class: "model-choice-grid",
	role: "group",
	"aria-label": "Wake-word models to train"
}, Op = ["aria-pressed"], kp = ["aria-pressed"], Ap = ["aria-pressed"], jp = {
	key: 0,
	class: "nano-architecture-panel"
}, Mp = { class: "nano-architecture-heading" }, Np = {
	class: "nano-architecture-grid",
	role: "group",
	"aria-label": "NanoWakeWord architectures"
}, Pp = ["aria-pressed"], Fp = ["aria-pressed"], Ip = {
	key: 1,
	class: "hard-negative-card"
}, Lp = { class: "hard-negative-head" }, Rp = { class: "hard-negative-engines" }, zp = { class: "field" }, Bp = {
	key: 0,
	class: "row"
}, Vp = ["disabled"], Hp = { class: "wizard-actions" }, Up = ["disabled"], Wp = { class: "workspace-advanced" }, Gp = { class: "row" }, Kp = ["disabled"], qp = ["disabled"], Jp = ["disabled"], Yp = {
	key: 2,
	class: "panel"
}, Xp = { class: "workspace-summary" }, Zp = { class: "wizard-actions" }, Qp = ["disabled"], $p = { class: "hero auto-hero" }, em = { class: "panel" }, tm = { class: "toggle-list" }, nm = { class: "form-grid" }, rm = { class: "field" }, im = { class: "field" }, am = {
	key: 0,
	class: "field"
}, om = ["value"], sm = { class: "field wide" }, cm = ["value"], lm = { class: "field" }, um = { class: "panel" }, dm = { class: "form-grid" }, fm = { class: "field" }, pm = { class: "field" }, mm = { class: "model-picker" }, hm = {
	class: "model-choice-grid",
	role: "group",
	"aria-label": "Auto Training wake-word models"
}, gm = ["aria-pressed"], _m = ["aria-pressed"], vm = ["aria-pressed"], ym = {
	key: 0,
	class: "nano-architecture-panel"
}, bm = { class: "nano-architecture-heading" }, xm = {
	class: "nano-architecture-grid",
	role: "group",
	"aria-label": "Auto Training NanoWakeWord architectures"
}, Sm = ["aria-pressed"], Cm = ["aria-pressed"], wm = {
	key: 1,
	class: "hard-negative-card"
}, Tm = { class: "hard-negative-head" }, Em = { class: "hard-negative-engines" }, Dm = { class: "field" }, Om = {
	key: 0,
	class: "row"
}, km = ["disabled"], Am = {
	key: 0,
	class: "training-summary-card"
}, jm = { class: "training-summary-grid" }, Mm = {
	key: 0,
	class: "summary-metrics"
}, Nm = { class: "stats" }, Pm = { class: "format-value" }, Fm = { class: "format-value" }, Im = { class: "panel" }, Lm = { class: "form-grid" }, Rm = { class: "field wide" }, zm = { class: "field wide" }, Bm = { class: "link-row" }, Vm = ["disabled"], Hm = ["disabled"], Um = { class: "toggle-list compact" }, Wm = { class: "panel action-panel" }, Gm = { class: "action-grid" }, Km = ["disabled"], qm = ["disabled"], Jm = ["disabled"], Ym = ["disabled"], Xm = { class: "audit" }, Zm = { class: "hero capture-hero" }, Qm = { class: "panel" }, $m = { class: "panel-head" }, eh = ["disabled"], th = { class: "stats" }, nh = { class: "panel" }, rh = {
	key: 0,
	class: "empty-state"
}, ih = {
	key: 1,
	class: "audio-list"
}, ah = {
	key: 0,
	class: "meta-row"
}, oh = ["onUpdate:modelValue"], sh = ["value"], ch = {
	key: 1,
	class: "transcript"
}, lh = {
	key: 2,
	class: "transcript"
}, uh = ["src"], dh = ["disabled", "onClick"], fh = ["disabled", "onClick"], ph = ["disabled", "onClick"], mh = {
	key: 0,
	class: "hero samples-hero"
}, hh = { class: "pill hero-pill" }, gh = { class: "panel" }, _h = { class: "panel-head sample-head" }, vh = { class: "segment-control" }, yh = { class: "row toolbar" }, bh = ["disabled"], xh = ["disabled"], Sh = ["disabled"], Ch = {
	key: 0,
	class: "empty-state"
}, wh = {
	key: 1,
	class: "audio-list compact-list"
}, Th = { class: "row" }, Eh = {
	key: 0,
	class: "pill warning"
}, Dh = {
	key: 0,
	class: "transcript"
}, Oh = {
	key: 1,
	class: "transcript"
}, kh = ["src"], Ah = ["onClick"], jh = ["onClick"], Mh = ["disabled", "onClick"], Nh = {
	key: 2,
	class: "pagination"
}, Ph = ["disabled"], Fh = ["disabled"], Ih = { class: "panel" }, Lh = { class: "dropzone" }, Rh = ["disabled"], zh = { class: "progress-card" }, Bh = { class: "progress-track" }, Vh = {
	key: 1,
	class: "wizard-actions"
}, Hh = { class: "hero data-hero" }, Uh = { class: "pill hero-pill" }, Wh = {
	key: 0,
	class: "panel storage-location-panel"
}, Gh = { class: "panel-head" }, Kh = ["disabled"], qh = { class: "storage-location" }, Jh = {
	key: 0,
	class: "pill success"
}, Yh = {
	key: 1,
	class: "pill neutral"
}, Xh = {
	key: 0,
	class: "data-warning"
}, Zh = { class: "panel" }, Qh = { class: "panel-head" }, $h = ["disabled"], eg = { class: "stats" }, tg = { class: "format-value" }, ng = {
	key: 0,
	class: "data-warning"
}, rg = { class: "panel-head" }, ig = { class: "number" }, ag = { class: "data-list" }, og = { class: "data-copy" }, sg = { class: "data-title" }, cg = {
	key: 0,
	class: "data-note"
}, lg = { class: "data-usage" }, ug = ["disabled", "onClick"], dg = {
	key: 1,
	class: "panel empty-state"
}, fg = {
	key: 1,
	class: "workspace-footer"
}, pg = { class: "row" }, mg = { class: "modal-head" }, hg = { class: "row" }, gg = {
	class: "modal link-modal",
	role: "dialog",
	"aria-modal": "true",
	"aria-label": "Link Tater"
}, _g = { class: "modal-head" }, vg = {
	key: 0,
	class: "link-success"
}, yg = {
	key: 1,
	class: "stack"
}, bg = { class: "field" }, xg = { class: "field" }, Sg = ["disabled"], Cg = "/static/images/tater-logo-primary.png", wg = "/static/images/tater-logo-light.png", Tg = 50, Eg = /* @__PURE__ */ pr({
	__name: "TrainerApp",
	setup(e) {
		let t = /* @__PURE__ */ P(null), n = /* @__PURE__ */ P(null), r = /* @__PURE__ */ P(null), i = K(() => J.trainingOverview), a = K(() => {
			let e = i.value?.speech;
			if (!e || !(e.target || e.accepted)) return null;
			let t = e.accepted.toLocaleString();
			return {
				...e,
				countLabel: e.target ? `${t} / ${e.target.toLocaleString()}` : t
			};
		}), o = /* @__PURE__ */ P(!0), s = /* @__PURE__ */ P(""), c = /* @__PURE__ */ P(""), l = /* @__PURE__ */ P(!1), u = [
			{
				id: "home",
				label: "Start",
				icon: "home"
			},
			{
				id: "firmware",
				label: "Wake words",
				icon: "wave"
			},
			{
				id: "captured",
				label: "Captures",
				icon: "inbox"
			},
			{
				id: "auto",
				label: "Auto training",
				icon: "refresh"
			}
		], d = K(() => J.wakeWordLibrary.find((e) => e.safe_word === J.selectedWord)), f = K(() => [
			...J.trainMicroWakeWord ? ["MicroWakeWord"] : [],
			...J.trainOpenWakeWord ? ["openWakeWord"] : [],
			...J.trainNanoWakeWordCnn ? ["NanoWakeWord CNN"] : [],
			...J.trainNanoWakeWordGru ? ["NanoWakeWord GRU"] : []
		]), p = K(() => {
			let e = String(J.training.safe_word || J.training.summary?.safe_word || ""), t = J.wakeWordLibrary.find((t) => t.safe_word === e)?.phrase;
			return (J.training.running ? t || J.session.raw_phrase : J.training.summary?.wake_word || t) || e || J.session.raw_phrase || "Wake word";
		}), m = K(() => {
			let e = J.samplePage[J.sampleBucket];
			return Rs.value.slice(e * Tg, (e + 1) * Tg);
		}), h = K(() => Math.max(1, Math.ceil(Rs.value.length / Tg))), g = K(() => J.auto.state || {}), _ = K(() => J.auto.runtime || {}), v = K(() => {
			let e = g.value, t = [];
			return e.last_review_result && t.push(`Last review: ${String(e.last_review_result).replaceAll("_", " ")}`), e.last_review_file && t.push(String(e.last_review_file)), e.last_review_transcript && t.push(`STT: “${e.last_review_transcript}”`), e.last_review_error && t.push(`Error: ${e.last_review_error}`), e.last_stt_engine && t.push(`STT engine: ${String(e.last_stt_engine).replaceAll("_", " ")}`), e.last_notify_at && t.push(e.last_notify_error ? `Publish failed: ${e.last_notify_error}` : `Wake word published ${Vc(e.last_notify_at)}`), t.join(" · ") || "No automatic review has run yet.";
		}), y = K(() => J.training.running ? {
			text: "Training running",
			tone: "warning"
		} : J.training.exit_code === 0 ? {
			text: "Training finished",
			tone: "success"
		} : J.training.exit_code === null ? {
			text: "Not started",
			tone: "neutral"
		} : {
			text: `Exit ${J.training.exit_code}`,
			tone: "error"
		}), b = K(() => _.value.review_running ? {
			text: `Transcribing ${_.value.review_file || "wake"}`,
			tone: "warning"
		} : J.training.running && J.auto.config?.enabled ? {
			text: "Training running",
			tone: "warning"
		} : J.auto.config?.enabled ? {
			text: "Enabled",
			tone: "success"
		} : {
			text: "Disabled",
			tone: "neutral"
		}), x = K(() => J.training.log_lines?.length ? J.training.log_lines : ["No training output yet."]), S = K(() => J.training.progress || null), C = K(() => {
			let e = String(S.value?.stage || "pipeline").split(":", 1)[0];
			return {
				starting: "Getting ready",
				datasets: "Training data",
				tts: "Speech generation",
				features: "Feature building",
				model: "Model training",
				boundary: "Wake boundary",
				calibration: "Calibration",
				package: "Packaging",
				openwakeword: "openWakeWord",
				nanowakeword: "NanoWakeWord",
				complete: "Finished",
				failed: "Needs attention",
				worker: i.value?.stages.find((e) => e.status === "running")?.title || "Current task",
				pipeline: "Live pipeline"
			}[e] || e.replaceAll("-", " ");
		}), w = K(() => {
			let e = S.value?.percent;
			if (e == null) return null;
			let t = Number(e);
			return Number.isFinite(t) ? Math.max(0, Math.min(100, t)) : null;
		}), ee = K(() => {
			let e = S.value;
			if (!e) return [];
			let t = [], n = Number(e.current), r = Number(e.total), i = String(e.unit || "items");
			return Number.isFinite(n) && Number.isFinite(r) && r > 0 ? t.push(`${Math.round(n).toLocaleString()} / ${Math.round(r).toLocaleString()} ${i}`) : Number.isFinite(n) && n > 0 && t.push(`${Math.round(n).toLocaleString()} ${i}`), e.elapsed && t.push(`Elapsed ${e.elapsed}`), e.eta && t.push(`About ${e.eta} left`), e.rate_text ? t.push(String(e.rate_text)) : Number(e.rate) > 0 && t.push(`${Number(e.rate).toLocaleString()} ${i}/sec`), t;
		}), te = K(() => {
			let e = String(J.session.safe_word || ""), t = J.wakeWords.filter((e) => !e.dual_model);
			return t.find((t) => String(t.key || "") === e) || t[0];
		}), T = K(() => {
			let e = J.training.summary, t = e?.models || [];
			return e?.wake_verifier ? [...t, e.wake_verifier] : t;
		}), E = K(() => (Array.isArray(J.training.summary?.models) ? J.training.summary.models : []).find((e) => e.failure_kind === "quality_rejected" && String(e.id || "").startsWith("nano_"))), ne = K(() => J.wakeWordLibrary.find((e) => e.safe_word === J.session.safe_word)), D = K(() => {
			let e = /* @__PURE__ */ new Map();
			for (let t of J.managedData.items || []) {
				let n = e.get(t.category) || [];
				n.push(t), e.set(t.category, n);
			}
			return Array.from(e, ([e, t]) => ({
				name: e,
				items: t
			}));
		}), re = K(() => J.trainNanoWakeWordCnn || J.trainNanoWakeWordGru), ie = K(() => J.autoForm.train_nanowakeword_cnn || J.autoForm.train_nanowakeword_gru), ae = K(() => [
			...J.trainMicroWakeWord ? ["MWW"] : [],
			...J.trainOpenWakeWord ? ["OWW"] : [],
			...re.value ? ["NWW"] : []
		]), oe = K(() => [
			...J.autoForm.train_microwakeword ? ["MWW"] : [],
			...J.autoForm.train_openwakeword ? ["OWW"] : [],
			...ie.value ? ["NWW"] : []
		]);
		L([() => J.language, () => J.ttsMode], Js), L([
			() => J.activeView,
			() => J.wizardStep,
			() => J.session.safe_word,
			() => J.session.language
		], ([e, t, n]) => {
			e === "trainer" && t >= 2 && n && Ec({ automatic: !0 });
		}), L(() => J.toast.serial, () => window.setTimeout(() => {
			J.toast.message = "";
		}, 4500)), L(x, async () => {
			o.value && (await _n(), o.value && n.value && (n.value.scrollTop = n.value.scrollHeight));
		}), L(() => J.activeView, async (e) => {
			await _n(), window.scrollTo(0, 0), e === "training" && ce();
		}), L(() => J.consoleOpen, async (e) => {
			await _n(), e && r.value && !r.value.open ? (r.value.showModal(), ce()) : e || r.value?.close();
		}), Or(() => {
			zc(), document.addEventListener("keydown", O);
		}), jr(() => {
			Bc(), document.removeEventListener("keydown", O);
		});
		function O(e) {
			e.key === "Escape" && (J.taterLinkOpen = !1, J.trimItem = null);
		}
		function se() {
			let e = n.value;
			if (!e) return;
			let t = e.scrollHeight - e.clientHeight - e.scrollTop;
			o.value = t <= 32;
		}
		function ce() {
			let e = n.value;
			e && (o.value = !0, e.scrollTop = e.scrollHeight);
		}
		function le(e) {
			J.activeView = e, document.querySelectorAll("details.workspace-more[open]").forEach((e) => e.removeAttribute("open")), (e === "home" ? dc(!0, !0) : e === "auto" ? ac(!1) : e === "captured" ? Xs() : e === "samples" ? Ys() : e === "firmware" ? Promise.all([uc(), dc()]) : e === "data" ? gc() : Promise.resolve()).catch((e) => Z(e instanceof Error ? e.message : "Refresh failed.", "error"));
		}
		function ue(e) {
			J.sampleBucket = e;
		}
		function fe(e, t) {
			J.trimBucket = t, J.trimItem = e;
		}
		function pe() {
			re.value ? (J.trainNanoWakeWordCnn = !1, J.trainNanoWakeWordGru = !1) : J.trainNanoWakeWordCnn = !0;
		}
		function me() {
			ie.value ? (J.autoForm.train_nanowakeword_cnn = !1, J.autoForm.train_nanowakeword_gru = !1) : J.autoForm.train_nanowakeword_cnn = !0;
		}
		function he(e) {
			return new Set(String(e || "").split(/[\n,]+/).map((e) => e.trim().toLocaleLowerCase()).filter(Boolean)).size;
		}
		function ge() {
			s.value = J.autoForm.tater_url || "http://127.0.0.1:8501", c.value = "", l.value = !1, J.taterLinkOpen = !0, _n(() => document.querySelector("#pairing-code")?.focus());
		}
		function _e() {
			let e = c.value.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8);
			c.value = e.length > 4 ? `${e.slice(0, 4)}-${e.slice(4)}` : e;
		}
		async function ve() {
			if (!s.value.trim() || !c.value.trim()) {
				Z("Tater address and pairing code are required.", "warning");
				return;
			}
			l.value = await cc(s.value, c.value);
		}
		function ye(e) {
			let t = [];
			return e.source_device && t.push(String(e.source_device)), e.wake_word && t.push(String(e.wake_word)), e.max_probability !== null && e.max_probability !== void 0 && t.push(`max ${e.max_probability}`), e.average_probability !== null && e.average_probability !== void 0 && t.push(`avg ${e.average_probability}`), e.detection_profile && t.push(`profile ${String(e.detection_profile).replaceAll("_", " ")}`), e.auto_review_status && t.push(`auto ${String(e.auto_review_status).replaceAll("_", " ")}`), e.vad_max_probability !== null && e.vad_max_probability !== void 0 && t.push(`VAD ${e.vad_max_probability}`), t;
		}
		function be(e) {
			let t = [];
			e.original_name && e.original_name !== e.saved_as && t.push(`From ${e.original_name}`);
			let n = Vc(e.reviewed_at || e.received_at || e.created_at);
			return n && t.push(`Saved ${n}`), e.message && t.push(String(e.message)), e.auto_negative && t.push("Auto-reviewed false positive"), e.auto_positive && t.push("Auto-promoted close miss"), t.join(" · ") || "Training sample";
		}
		function xe(e) {
			let t = e.trim().toLowerCase();
			return /^(✓|✅)|success|finished/.test(t) ? "success" : /^(✗|❌)|error|failed|traceback/.test(t) ? "error" : /^(⚠|warning)/.test(t) ? "warning" : /^={4,}|^-----|^=====/.test(t) ? "heading" : "";
		}
		function Se(e) {
			J.selectedWord = e.safe_word, J.activeView = "word";
		}
		async function Ce() {
			if (J.training.running || Y("session")) {
				Z("Wait for the active training run before creating another word.", "warning");
				return;
			}
			J.session.safe_word && (await Ks(), J.session.safe_word) || (J.phrase = "", J.selectedWord = "", J.wizardRetrain = !1, J.wizardStep = 0, J.activeView = "trainer");
		}
		async function we(e) {
			return J.session.safe_word === e.safe_word ? !0 : J.training.running ? (Z("Wait for training before changing the recording workspace.", "warning"), !1) : J.session.safe_word && (await Ks(), J.session.safe_word) ? !1 : (await fc(e), J.session.safe_word === e.safe_word);
		}
		async function j(e) {
			await we(e) && (J.selectedWord = e.safe_word, J.wizardRetrain = !0, J.wizardStep = 2, J.activeView = "trainer");
		}
		async function Te(e) {
			await we(e) && (J.selectedWord = e.safe_word, le("samples"));
		}
		async function Ee() {
			if (!J.session.safe_word) {
				let e = J.wakeWordLibrary.find((e) => e.phrase.trim().toLocaleLowerCase() === J.phrase.trim().toLocaleLowerCase());
				if (e) {
					Se(e), Z("This phrase is already saved. Open its results or train a new version.", "warning");
					return;
				}
				if (await Gs(), !J.session.safe_word) return;
			}
			await Ys(!0), J.wizardStep = 1;
		}
		async function M() {
			await Ks(), J.session.safe_word || (J.wizardStep = 0);
		}
		function De() {
			let e = String(J.training.safe_word || J.training.summary?.safe_word || J.session.safe_word || ""), t = J.wakeWordLibrary.find((t) => t.safe_word === e);
			t ? Se(t) : le("firmware");
		}
		return (e, _) => (B(), V("div", uf, [
			H("header", df, [H("div", ff, [H("picture", { class: "tater-brand-symbol" }, [H("source", {
				media: "(prefers-color-scheme: light)",
				srcset: wg
			}), H("img", {
				class: "tater-brand-logo",
				src: Cg,
				alt: "Tater",
				width: "112",
				height: "56"
			})]), H("div", null, [_[75] ||= H("h1", null, "Wake Word Trainer", -1), H("div", pf, [
				H("span", null, A("Apple Silicon · local trainer"), 1),
				H("small", null, A("v49")),
				H("small", { title: F(J).liveState === "live" ? "Updates arrive automatically" : "Updates retry automatically when the connection returns" }, A({
					live: "Live",
					connecting: "Connecting…",
					reconnecting: "Reconnecting…",
					polling: "Auto refresh",
					paused: "Paused"
				}[F(J).liveState]), 9, mf)
			])])]), H("nav", hf, [
				(B(), V(z, null, R(u, (e) => H("button", {
					key: e.id,
					type: "button",
					"aria-current": F(J).activeView === e.id || e.id === "firmware" && F(J).activeView === "word" ? "page" : void 0,
					onClick: (t) => le(e.id)
				}, [
					U($, { name: e.icon }, null, 8, ["name"]),
					W(A(e.label), 1),
					e.id === "captured" && F(J).captured.captured_count ? (B(), V("span", _f, A(F(J).captured.captured_count), 1)) : G("", !0)
				], 8, gf)), 64)),
				F(Ls) ? (B(), V("button", {
					key: 0,
					type: "button",
					"aria-current": F(J).activeView === "training" ? "page" : void 0,
					onClick: _[0] ||= (e) => le("training")
				}, [U($, { name: "activity" }), _[76] ||= W("Training", -1)], 8, vf)) : G("", !0),
				H("details", yf, [_[77] ||= H("summary", null, "More", -1), H("div", null, [
					F(J).session.safe_word ? (B(), V("button", {
						key: 0,
						type: "button",
						onClick: _[1] ||= (e) => le("trainer")
					}, "Resume setup · " + A(F(J).session.raw_phrase), 1)) : G("", !0),
					H("button", {
						type: "button",
						onClick: _[2] ||= (e) => le("samples")
					}, "Samples"),
					H("button", {
						type: "button",
						onClick: _[3] ||= (e) => le("data")
					}, "Data & storage"),
					H("button", {
						type: "button",
						onClick: _[4] ||= (e) => le("community")
					}, "Community training"),
					H("button", {
						type: "button",
						onClick: _[5] ||= (e) => F(J).pocketSetupOpen = !0
					}, "Pocket setup"),
					H("button", {
						type: "button",
						onClick: ge
					}, A(F(zs) ? "Tater connection" : "Link Tater"), 1)
				])])
			])]),
			F(J).training.running && F(J).activeView !== "training" ? (B(), V("div", bf, [H("span", xf, [
				U($, { name: "activity" }),
				W("Training “" + A(p.value) + "” · " + A(C.value), 1),
				w.value === null ? G("", !0) : (B(), V(z, { key: 0 }, [W(" · " + A(w.value.toFixed(1)) + "%", 1)], 64))
			]), H("button", {
				type: "button",
				onClick: _[6] ||= (e) => le("training")
			}, [_[78] ||= W("Open training", -1), U($, { name: "external" })])])) : G("", !0),
			H("main", Sf, [F(J).initialized ? (B(), V(z, { key: 1 }, [
				U(rd, {
					open: F(J).pocketSetupOpen,
					"onUpdate:open": _[7] ||= (e) => F(J).pocketSetupOpen = e,
					"show-banner": (F(J).activeView === "home" || F(J).activeView === "trainer") && F(J).ttsMode !== "piper" && [
						"en",
						"fr",
						"de",
						"it",
						"pt",
						"es"
					].includes(F(J).language),
					language: F(J).activeView === "community" ? "en" : [
						"en",
						"fr",
						"de",
						"it",
						"pt",
						"es"
					].includes(F(J).language) ? F(J).language : "en"
				}, null, 8, [
					"open",
					"show-banner",
					"language"
				]),
				F(J).activeView === "community" ? (B(), oa(zu, {
					key: 0,
					onPocket: _[8] ||= (e) => F(J).pocketSetupOpen = !0
				})) : G("", !0),
				F(J).activeView === "trainer" ? (B(), V(z, { key: 1 }, [
					H("button", {
						type: "button",
						class: "workspace-back",
						onClick: _[9] ||= (e) => F(J).activeView = "home"
					}, [U($, { name: "back" }), _[80] ||= W("Back to start", -1)]),
					H("header", wf, [H("div", null, [
						H("span", Tf, A(F(J).wizardRetrain ? "Improve an existing word" : "New wake word"), 1),
						H("h2", null, A(F(J).wizardRetrain ? `Train a new version of “${F(J).phrase}”` : "Create a wake word"), 1),
						_[81] ||= H("p", null, "Phrase → recordings → models → review.", -1)
					]), F(J).session.safe_word ? (B(), V("span", Ef, A(F(J).session.raw_phrase), 1)) : G("", !0)]),
					H("div", Df, [(B(), V(z, null, R([
						"Phrase",
						"Recordings",
						"Models",
						"Review"
					], (e, t) => H("button", {
						key: e,
						type: "button",
						"aria-current": F(J).wizardStep === t ? "step" : void 0,
						disabled: t > 0 && !F(J).session.safe_word || t === 3 && !f.value.length,
						onClick: (e) => F(J).wizardStep = t
					}, [H("b", null, A(t < F(J).wizardStep ? "✓" : t + 1), 1), W(A(e), 1)], 8, Of)), 64))])
				], 64)) : G("", !0),
				F(J).activeView === "home" ? (B(), oa(zl, {
					key: 2,
					onCreate: Ce,
					onOpen: Se,
					onBrowse: _[10] ||= (e) => le("firmware")
				})) : F(J).activeView === "firmware" || F(J).activeView === "word" && !d.value ? (B(), oa(zl, {
					key: 3,
					library: "",
					onCreate: Ce,
					onOpen: Se
				})) : F(J).activeView === "word" && d.value ? (B(), oa(lf, {
					key: 4,
					word: d.value,
					onRetrain: j,
					onRecordings: Te
				}, null, 8, ["word"])) : F(J).activeView === "training" ? (B(), V(z, { key: 5 }, [
					H("button", {
						type: "button",
						class: "workspace-back",
						onClick: De
					}, [U($, { name: "back" }), _[82] ||= W("Back to wake word", -1)]),
					H("header", kf, [H("div", null, [
						_[83] ||= H("span", { class: "eyebrow" }, "Training workspace", -1),
						H("h2", null, A(F(J).training.running ? "Training" : "Training results for") + " “" + A(p.value) + "”", 1),
						H("p", null, A(F(J).training.running ? "The current published version and its JSON links stay available while this run trains." : "Review the report, view saved results, or train another version."), 1)
					]), H("span", { class: k(["pill", y.value.tone]) }, A(y.value.text), 3)]),
					H("div", Af, [H("section", jf, [
						H("header", Mf, [H("div", null, [_[84] ||= H("h3", null, "Training pipeline", -1), i.value?.stages.length ? (B(), V("p", Nf, [W(A(i.value.completed) + " of " + A(i.value.stages.length) + " stages done", 1), F(J).training.running ? (B(), V(z, { key: 0 }, [W(" · " + A(i.value.remaining) + " waiting", 1)], 64)) : G("", !0)])) : (B(), V("p", Pf, "Loading the overall training stages…"))]), H("button", {
							type: "button",
							onClick: _[11] ||= (e) => F(J).consoleOpen = !0
						}, [U($, { name: "file" }), _[85] ||= W("View log", -1)])]),
						a.value && !a.value.complete ? (B(), V("div", Ff, [
							H("div", If, [_[86] ||= H("span", null, "Accepted wake-word samples", -1), H("strong", null, A(a.value.countLabel), 1)]),
							a.value.percent === null ? G("", !0) : (B(), V("div", {
								key: 0,
								class: "console-progress-track",
								role: "progressbar",
								"aria-label": "Accepted wake-word samples",
								"aria-valuenow": a.value.accepted,
								"aria-valuemax": a.value.target ?? void 0,
								"aria-valuemin": "0"
							}, [H("i", { style: de({ width: `${a.value.percent}%` }) }, null, 4)], 8, Lf)),
							_[87] ||= H("small", null, "Clips count after passing speech and audio checks. Rejected clips are replaced.", -1)
						])) : G("", !0),
						S.value ? (B(), V("div", {
							key: 1,
							class: k(["console-progress", {
								indeterminate: w.value === null && !["complete", "failed"].includes(S.value.status || ""),
								complete: S.value.status === "complete",
								failed: S.value.status === "failed"
							}])
						}, [
							H("div", Rf, [H("div", null, [_[88] ||= H("span", null, "Current task progress", -1), H("strong", null, A(S.value.label || "Working…"), 1)]), H("b", null, A(S.value.status === "failed" ? "Failed" : S.value.status === "complete" ? "Done" : w.value === null ? "Working" : `${w.value.toFixed(1)}%`), 1)]),
							H("div", {
								class: "console-progress-track",
								role: "progressbar",
								"aria-label": "Current training task progress",
								"aria-valuenow": w.value ?? void 0,
								"aria-valuemin": "0",
								"aria-valuemax": "100"
							}, [H("i", { style: de({ width: ["complete", "failed"].includes(S.value.status || "") ? "100%" : w.value === null ? "38%" : `${w.value}%` }) }, null, 4)], 8, zf),
							ee.value.length ? (B(), V("div", Bf, [(B(!0), V(z, null, R(ee.value, (e) => (B(), V("span", { key: e }, A(e), 1))), 128))])) : G("", !0)
						], 2)) : G("", !0),
						i.value?.stages.length ? (B(), V("div", Vf, [(B(!0), V(z, null, R(i.value.stages, (e) => (B(), V("article", {
							key: e.stage,
							class: k(e.status),
							"aria-current": e.status === "running" ? "step" : void 0
						}, [
							U($, { name: e.status === "complete" ? "check" : e.status === "running" ? "activity" : "circle" }, null, 8, ["name"]),
							H("div", null, [
								H("strong", null, A(e.title), 1),
								e.status === "running" || e.status === "failed" ? (B(), V("small", Uf, A(e.label), 1)) : G("", !0),
								e.stage === "speech" && a.value?.complete ? (B(), V("small", Wf, A(a.value.countLabel) + " accepted samples", 1)) : G("", !0)
							]),
							H("span", { class: k(["pill", e.status === "complete" ? "success" : e.status === "failed" ? "error" : ""]) }, A(e.status === "complete" ? "Done" : e.status === "failed" ? "Stopped" : e.status === "running" ? "Running" : "Waiting"), 3)
						], 10, Hf))), 128))])) : G("", !0)
					]), H("aside", Gf, [H("section", Kf, [_[94] ||= H("h3", null, "This training run", -1), H("dl", qf, [
						H("div", null, [_[89] ||= H("dt", null, "Wake word", -1), H("dd", null, A(p.value), 1)]),
						H("div", null, [_[90] ||= H("dt", null, "Trainer", -1), H("dd", null, A("Apple Silicon · local trainer"), 1)]),
						H("div", null, [_[91] ||= H("dt", null, "Recordings", -1), H("dd", null, A(F(Ns)) + " personal · " + A(F(Ps)) + " negatives", 1)]),
						F(J).trainingTargets.length ? (B(), V("div", Jf, [_[92] ||= H("dt", null, "Requested models", -1), H("dd", null, A(F(J).trainingTargets.join(", ")), 1)])) : G("", !0),
						_[93] ||= H("div", null, [H("dt", null, "Published JSON"), H("dd", null, "Existing versions remain available")], -1)
					])]), _[95] ||= ma("<section class=\"panel\"><h3>When it is ready</h3><p class=\"workspace-note\">Validation results, a saved version, and its JSON links appear on the word’s page.</p><div class=\"row\"><span class=\"pill\">Bundle JSON</span><span class=\"pill\">ESPHome JSON with MicroWakeWord</span></div></section>", 1)])]),
					!F(J).training.running && F(J).training.summary?.models?.length ? (B(), V("section", Yf, [H("header", null, [
						H("div", { class: k(["summary-mark", F(J).training.summary.tone]) }, A(F(J).training.summary.tone === "success" ? "✓" : F(J).training.summary.tone === "error" ? "×" : "!"), 3),
						H("div", null, [
							_[96] ||= H("span", { class: "eyebrow" }, "Last completed run", -1),
							H("h4", null, A(F(J).training.summary.wake_word), 1),
							H("p", null, [W(A(F(J).training.summary.message), 1), F(J).training.summary.completed_at ? (B(), V(z, { key: 0 }, [W(" · " + A(F(Vc)(F(J).training.summary.completed_at)), 1)], 64)) : G("", !0)])
						]),
						H("span", { class: k(["pill", F(J).training.summary.tone]) }, A(F(J).training.summary.overall), 3)
					]), H("div", Xf, [(B(!0), V(z, null, R(T.value, (e) => (B(), V("article", {
						key: e.id,
						class: k(e.tone)
					}, [
						H("header", null, [H("div", null, [H("span", null, A(e.id.replaceAll("_", " ")), 1), H("strong", null, A(e.label), 1)]), H("b", null, A(e.rating), 1)]),
						H("p", null, A(e.message), 1),
						e.metrics?.length ? (B(), V("div", Zf, [(B(!0), V(z, null, R(e.metrics, (e) => (B(), V("span", { key: `${e.label}-${e.value}` }, [H("small", null, A(e.label), 1), H("strong", null, A(e.value), 1)]))), 128))])) : G("", !0)
					], 2))), 128))])])) : G("", !0),
					H("div", Qf, [F(J).training.running ? (B(), V("button", {
						key: 0,
						type: "button",
						disabled: F(Y)("session"),
						onClick: _[12] ||= (...e) => F(Ks) && F(Ks)(...e)
					}, [U($, { name: "stop" }), _[97] ||= W("Stop training", -1)], 8, $f)) : F(J).session.safe_word ? (B(), V("button", {
						key: 1,
						type: "button",
						disabled: F(Y)("session"),
						onClick: M
					}, "End setup session", 8, ep)) : (B(), V("span", tp, "Every saved version stays in your library.")), H("button", {
						type: "button",
						class: "primary",
						onClick: De
					}, [W(A(F(J).training.running ? "View current word" : "View results & JSON"), 1), U($, { name: "next" })])])
				], 64)) : F(J).activeView === "trainer" && F(J).wizardStep !== 1 ? (B(), V(z, { key: 6 }, [F(J).wizardStep === 0 ? (B(), V("section", np, [
					H("header", rp, [
						_[98] ||= H("div", { class: "number" }, "1", -1),
						_[99] ||= H("div", null, [H("h3", null, "Phrase + voice"), H("p", null, "The phrase and voice route lock while a session is active.")], -1),
						H("span", { class: k(["pill", F(J).session.safe_word ? "success" : ""]) }, A(F(J).session.safe_word ? `Session · ${F(J).session.safe_word}` : "No session"), 3)
					]),
					H("div", ip, [
						H("label", ap, [_[100] ||= H("span", null, "Wake phrase", -1), I(H("input", {
							"onUpdate:modelValue": _[13] ||= (e) => F(J).phrase = e,
							type: "text",
							placeholder: "e.g. \"hey tater\"",
							disabled: !!F(J).session.safe_word || F(Y)("session"),
							onKeyup: us(Ee, ["enter"])
						}, null, 40, op), [[$o, F(J).phrase]])]),
						H("label", sp, [
							_[101] ||= H("span", null, "Language", -1),
							I(H("select", {
								"onUpdate:modelValue": _[14] ||= (e) => F(J).language = e,
								disabled: !!F(J).session.safe_word || F(Y)("session")
							}, [(B(!0), V(z, null, R(F(J).languages, (e) => (B(), V("option", {
								key: e.code,
								value: e.code
							}, A(e.label), 9, lp))), 128))], 8, cp), [[ns, F(J).language]]),
							H("small", null, A(F(Is)), 1)
						]),
						F(J).language === "en" && F(J).ttsMode !== "piper" ? (B(), V("label", up, [
							_[102] ||= H("span", null, "English accent emphasis", -1),
							I(H("select", {
								"onUpdate:modelValue": _[15] ||= (e) => F(J).englishAccent = e,
								disabled: !!F(J).session.safe_word || F(Y)("session")
							}, [(B(!0), V(z, null, R(F(J).englishAccents, (e) => (B(), V("option", {
								key: e.code,
								value: e.code
							}, A(e.label), 9, fp))), 128))], 8, dp), [[ns, F(J).englishAccent]]),
							_[103] ||= H("small", null, "Designed voices emphasize this accent. Reference voices retain their original accents.", -1)
						])) : G("", !0),
						H("label", pp, [
							_[104] ||= H("span", null, "TTS source", -1),
							I(H("select", {
								"onUpdate:modelValue": _[16] ||= (e) => F(J).ttsMode = e,
								disabled: !!F(J).session.safe_word || F(Y)("session")
							}, [
								H("option", {
									value: "hybrid",
									disabled: !F(J).languages.find((e) => e.code === F(J).language)?.engines?.some((e) => e !== "piper")
								}, "Qwen + Pocket + Piper · recommended", 8, hp),
								H("option", {
									value: "piper_pocket",
									disabled: !F(J).languages.find((e) => e.code === F(J).language)?.engines?.includes("pocket")
								}, "Piper + Pocket · lightweight cloning", 8, gp),
								H("option", {
									value: "piper",
									disabled: !F(J).languages.find((e) => e.code === F(J).language)?.engines?.includes("piper")
								}, "Piper only · legacy", 8, _p)
							], 8, mp), [[ns, F(J).ttsMode]]),
							_[105] ||= H("small", null, "Models download once and stay cached.", -1)
						])
					]),
					F(J).language === "en" && F(J).ttsMode !== "piper" && F(J).session.child_voice_mix !== "off" ? (B(), V("p", vp, "English voices: 50% children, 10% teenagers, 40% adults. JIBO and SpeechOcean reference audio downloads once (about 3 GB) and stays in your data folder.")) : G("", !0),
					H("div", yp, [
						F(J).session.safe_word ? (B(), V("button", {
							key: 1,
							type: "button",
							class: "button danger",
							disabled: F(Y)("session"),
							onClick: M
						}, A(F(Y)("session") ? "Stopping…" : F(J).training.running ? "Stop training + end session" : "End setup session"), 9, xp)) : (B(), V("button", {
							key: 0,
							type: "button",
							class: "button primary",
							disabled: F(Y)("session") || !F(J).phrase.trim(),
							onClick: Ee
						}, A(F(Y)("session") ? "Starting…" : "Continue"), 9, bp)),
						F(J).session.safe_word ? (B(), V("button", {
							key: 2,
							type: "button",
							class: "primary",
							onClick: Ee
						}, "Continue to recordings")) : G("", !0),
						H("button", {
							type: "button",
							disabled: !F(J).phrase.trim(),
							onClick: _[17] ||= (...e) => F(qs) && F(qs)(...e)
						}, "System preview", 8, Sp)
					])
				])) : F(J).wizardStep === 2 ? (B(), V("section", Cp, [
					H("header", wp, [
						_[106] ||= H("div", { class: "number" }, "3", -1),
						_[107] ||= H("div", null, [H("h3", null, "Train wake word"), H("p", null, "Personal positives and reviewed false-wake negatives are automatically included.")], -1),
						H("span", { class: k(["pill", y.value.tone]) }, A(y.value.text), 3)
					]),
					H("div", Tp, [
						H("article", null, [_[108] ||= H("span", null, "Positive samples", -1), H("strong", null, A(F(Ns)), 1)]),
						H("article", null, [_[109] ||= H("span", null, "Negative samples", -1), H("strong", null, A(F(Ps)), 1)]),
						_[110] ||= H("article", null, [H("span", null, "Training format"), H("strong", { class: "format-value" }, "16 kHz · mono · WAV")], -1)
					]),
					H("div", Ep, [
						H("div", Dp, [
							H("button", {
								type: "button",
								class: k(["model-choice", { active: F(J).trainMicroWakeWord }]),
								"aria-pressed": F(J).trainMicroWakeWord,
								onClick: _[18] ||= (e) => F(J).trainMicroWakeWord = !F(J).trainMicroWakeWord
							}, [..._[111] ||= [
								H("i", null, "MWW", -1),
								H("span", null, [H("strong", null, "MicroWakeWord"), H("small", null, "TFLite for ESP32 satellites and ESPHome.")], -1),
								H("b", null, "✓", -1)
							]], 10, Op),
							H("button", {
								type: "button",
								class: k(["model-choice", { active: F(J).trainOpenWakeWord }]),
								"aria-pressed": F(J).trainOpenWakeWord,
								onClick: _[19] ||= (e) => F(J).trainOpenWakeWord = !F(J).trainOpenWakeWord
							}, [..._[112] ||= [
								H("i", null, "OWW", -1),
								H("span", null, [H("strong", null, "openWakeWord"), H("small", null, "ONNX for satellites with OWW support.")], -1),
								H("b", null, "✓", -1)
							]], 10, kp),
							H("button", {
								type: "button",
								class: k(["model-choice", { active: re.value }]),
								"aria-pressed": re.value,
								onClick: pe
							}, [..._[113] ||= [
								H("i", null, "NWW", -1),
								H("span", null, [H("strong", null, "NanoWakeWord"), H("small", null, "ONNX with selectable CNN and GRU builds.")], -1),
								H("b", null, "✓", -1)
							]], 10, Ap)
						]),
						re.value ? (B(), V("div", jp, [H("div", Mp, [_[114] ||= H("div", null, [H("strong", null, "NanoWakeWord architectures"), H("small", null, "Select either architecture or train both.")], -1), H("span", null, A(F(J).trainNanoWakeWordCnn && F(J).trainNanoWakeWordGru ? "2 selected" : "1 selected"), 1)]), H("div", Np, [H("button", {
							type: "button",
							class: k(["architecture-choice", { active: F(J).trainNanoWakeWordCnn }]),
							"aria-pressed": F(J).trainNanoWakeWordCnn,
							onClick: _[20] ||= (e) => F(J).trainNanoWakeWordCnn = !F(J).trainNanoWakeWordCnn
						}, [..._[115] ||= [
							H("i", null, "CNN", -1),
							H("span", null, [H("strong", null, "CNN"), H("small", null, "Recommended default with stronger recall.")], -1),
							H("b", null, "✓", -1)
						]], 10, Pp), H("button", {
							type: "button",
							class: k(["architecture-choice", { active: F(J).trainNanoWakeWordGru }]),
							"aria-pressed": F(J).trainNanoWakeWordGru,
							onClick: _[21] ||= (e) => F(J).trainNanoWakeWordGru = !F(J).trainNanoWakeWordGru
						}, [..._[116] ||= [
							H("i", null, "GRU", -1),
							H("span", null, [H("strong", null, "GRU"), H("small", null, "Recurrent model tuned for fewer false triggers.")], -1),
							H("b", null, "✓", -1)
						]], 10, Fp)])])) : G("", !0),
						ae.value.length ? (B(), V("section", Ip, [
							H("header", Lp, [
								_[117] ||= H("div", { class: "hard-negative-icon" }, "−", -1),
								_[118] ||= H("div", null, [
									H("span", { class: "eyebrow" }, "Optional precision tuning"),
									H("strong", null, "Hard negative training"),
									H("small", null, "Teach the selected models which similar-sounding phrases must not wake the assistant.")
								], -1),
								H("b", null, A(he(F(J).generatedNegativePhrases) ? `${he(F(J).generatedNegativePhrases)} phrase${he(F(J).generatedNegativePhrases) === 1 ? "" : "s"}` : "Optional"), 1)
							]),
							H("div", Rp, [_[119] ||= H("span", null, "Applied to", -1), (B(), V(z, null, R([
								"MWW",
								"OWW",
								"NWW"
							], (e) => H("i", {
								key: e,
								class: k({ active: ae.value.includes(e) })
							}, A(e), 3)), 64))]),
							H("label", zp, [
								_[120] ||= H("span", null, "Phrases to reject", -1),
								I(H("textarea", {
									"onUpdate:modelValue": _[22] ||= (e) => F(J).generatedNegativePhrases = e,
									rows: "4",
									placeholder: "One phrase per line"
								}, null, 512), [[$o, F(J).generatedNegativePhrases]]),
								_[121] ||= H("small", null, "One phrase per line. Each selected engine synthesizes and validates these near-misses alongside reviewed recordings and its broad negative data.", -1)
							]),
							F(wc)(F(J).session.language || F(J).language) ? (B(), V("div", Bp, [H("button", {
								type: "button",
								disabled: !(F(J).session.raw_phrase || F(J).phrase).trim() || F(Y)("suggest-rejects"),
								onClick: _[23] ||= (e) => F(Ec)()
							}, A(F(Y)("suggest-rejects") ? "Finding sound-alikes…" : "Add sound-alikes"), 9, Vp)])) : G("", !0),
							_[122] ||= H("footer", null, [H("span", null, "Unchanged phrases reuse their cached audio on later runs."), H("strong", null, "The actual wake phrase is ignored automatically.")], -1)
						])) : G("", !0)
					]),
					H("div", Hp, [H("button", {
						type: "button",
						onClick: _[24] ||= (e) => F(J).wizardStep = 1
					}, "Back to recordings"), H("button", {
						type: "button",
						class: "primary",
						disabled: !F(J).session.safe_word || !f.value.length || F(J).training.running || F(Y)("suggest-rejects"),
						onClick: _[25] ||= (e) => F(J).wizardStep = 3
					}, [_[123] ||= W("Review training", -1), U($, { name: "next" })], 8, Up)]),
					H("details", Wp, [_[124] ||= H("summary", null, "Additional training actions", -1), H("div", Gp, [
						H("button", {
							type: "button",
							class: "boundary-button",
							disabled: !ne.value?.boundary_only_ready || F(J).training.running || F(Y)("boundary-start"),
							onClick: _[26] ||= (...e) => F(Oc) && F(Oc)(...e)
						}, A(F(Y)("boundary-start") ? "Starting boundary…" : "Retrain boundary only"), 9, Kp),
						te.value ? (B(), V("button", {
							key: 0,
							type: "button",
							disabled: F(J).training.running || F(Y)("oww-retry"),
							onClick: _[27] ||= (e) => F(kc)(String(te.value.key || ""))
						}, A(F(Y)("oww-retry") ? "Starting OWW…" : "Retry OWW only"), 9, qp)) : G("", !0),
						E.value ? (B(), V("button", {
							key: 1,
							type: "button",
							disabled: F(J).training.running || F(Y)("nww-revalidate"),
							onClick: _[28] ||= (e) => F(Ac)(String(E.value.id || "").replace("nano_", ""), String(F(J).session.safe_word || ""))
						}, A(F(Y)("nww-revalidate") ? "Checking NWW…" : `Revalidate ${String(E.value.label || "NWW")} candidate`), 9, Jp)) : G("", !0)
					])])
				])) : (B(), V("section", Yp, [
					H("h3", null, "Ready to train “" + A(F(J).phrase) + "”", 1),
					H("dl", Xp, [
						_[125] ||= H("dt", null, "Language", -1),
						H("dd", null, A(F(J).languages.find((e) => e.code === F(J).language)?.label || F(J).language), 1),
						_[126] ||= H("dt", null, "Voice generation", -1),
						H("dd", null, A(F(Is)), 1),
						_[127] ||= H("dt", null, "English accent", -1),
						H("dd", null, A(F(J).englishAccents.find((e) => e.code === F(J).englishAccent)?.label || F(J).englishAccent), 1),
						_[128] ||= H("dt", null, "Recordings", -1),
						H("dd", null, A(F(Ns)) + " personal · " + A(F(Ps)) + " reviewed negatives · generated voices included", 1),
						_[129] ||= H("dt", null, "Models", -1),
						H("dd", null, A(f.value.join(", ")), 1),
						_[130] ||= H("dt", null, "Phrases to reject", -1),
						H("dd", null, A(he(F(J).generatedNegativePhrases)) + " configured", 1),
						_[131] ||= H("dt", null, "Your results", -1),
						_[132] ||= H("dd", null, "Saved validation report, version history, bundle JSON, and ESPHome JSON when MicroWakeWord is included.", -1)
					]),
					_[134] ||= H("p", { class: "workspace-note" }, "Earlier saved versions and their JSON links stay available throughout training.", -1),
					H("div", Zp, [H("button", {
						type: "button",
						onClick: _[29] ||= (e) => F(J).wizardStep = 2
					}, "Back to models"), H("button", {
						type: "button",
						class: "primary",
						disabled: F(J).training.running || F(Y)("training-start") || F(Y)("suggest-rejects") || !F(J).session.safe_word,
						onClick: _[30] ||= (...e) => F(Dc) && F(Dc)(...e)
					}, [U($, { name: "activity" }), _[133] ||= W("Start training", -1)], 8, Qp)])
				]))], 64)) : F(J).activeView === "auto" ? (B(), V(z, { key: 7 }, [
					H("section", $p, [_[135] ||= H("div", null, [
						H("span", { class: "eyebrow" }, "False-positive loop"),
						H("h2", null, "Auto Training"),
						H("p", null, "Transcribe captures, sort negatives, recover close misses, retrain on schedule, and publish through Tater.")
					], -1), H("span", { class: k(["pill hero-pill", b.value.tone]) }, A(b.value.text), 3)]),
					H("section", em, [
						_[145] ||= H("header", { class: "panel-head" }, [H("div", { class: "number" }, "1"), H("div", null, [H("h3", null, "Review rules"), H("p", null, "Conservative local STT keeps uncertain clips in the manual inbox.")])], -1),
						H("div", tm, [
							H("label", null, [I(H("input", {
								"onUpdate:modelValue": _[31] ||= (e) => F(J).autoForm.enabled = e,
								type: "checkbox"
							}, null, 512), [[es, F(J).autoForm.enabled]]), _[136] ||= H("span", null, [H("strong", null, "Enable Auto Training"), H("small", null, "Queue eligible wake triggers for local transcription.")], -1)]),
							H("label", null, [I(H("input", {
								"onUpdate:modelValue": _[32] ||= (e) => F(J).autoForm.delete_confirmed_wakes = e,
								type: "checkbox"
							}, null, 512), [[es, F(J).autoForm.delete_confirmed_wakes]]), _[137] ||= H("span", null, [H("strong", null, "Delete confirmed good wakes"), H("small", null, "Remove normal triggers when STT confirms the phrase.")], -1)]),
							H("label", null, [I(H("input", {
								"onUpdate:modelValue": _[33] ||= (e) => F(J).autoForm.promote_close_misses = e,
								type: "checkbox"
							}, null, 512), [[es, F(J).autoForm.promote_close_misses]]), _[138] ||= H("span", null, [H("strong", null, "Promote confirmed close misses"), H("small", null, "Move verified close misses into positive samples.")], -1)])
						]),
						H("div", nm, [
							H("label", rm, [_[139] ||= H("span", null, "Wake phrase", -1), I(H("input", {
								"onUpdate:modelValue": _[34] ||= (e) => F(J).autoForm.wake_phrase = e,
								type: "text"
							}, null, 512), [[$o, F(J).autoForm.wake_phrase]])]),
							H("label", im, [_[140] ||= H("span", null, "STT language", -1), I(H("input", {
								"onUpdate:modelValue": _[35] ||= (e) => F(J).autoForm.language = e,
								type: "text"
							}, null, 512), [[$o, F(J).autoForm.language]])]),
							String(F(J).autoForm.language).toLowerCase().startsWith("en") ? (B(), V("label", am, [
								_[141] ||= H("span", null, "English accent emphasis", -1),
								I(H("select", { "onUpdate:modelValue": _[36] ||= (e) => F(J).autoForm.english_accent = e }, [(B(!0), V(z, null, R(F(J).englishAccents, (e) => (B(), V("option", {
									key: e.code,
									value: e.code
								}, A(e.label), 9, om))), 128))], 512), [[ns, F(J).autoForm.english_accent]]),
								_[142] ||= H("small", null, "Used when Auto Training needs to regenerate English TTS.", -1)
							])) : G("", !0),
							H("label", sm, [
								_[143] ||= H("span", null, "STT engine", -1),
								I(H("select", { "onUpdate:modelValue": _[37] ||= (e) => F(J).autoForm.stt_engine = e }, [(B(!0), V(z, null, R(F(Bs), (e) => (B(), V("option", {
									key: e.id || e.value,
									value: e.id || e.value
								}, A(e.label || e.name || e.id), 9, cm))), 128))], 512), [[ns, F(J).autoForm.stt_engine]]),
								H("small", null, A(F(Bs).find((e) => (e.id || e.value) === F(J).autoForm.stt_engine)?.description || "Runs locally on this trainer."), 1)
							]),
							H("label", lm, [_[144] ||= H("span", null, "Minimum transcript characters", -1), I(H("input", {
								"onUpdate:modelValue": _[38] ||= (e) => F(J).autoForm.minimum_transcript_chars = e,
								min: "1",
								max: "100",
								type: "number"
							}, null, 512), [[
								$o,
								F(J).autoForm.minimum_transcript_chars,
								void 0,
								{ number: !0 }
							]])])
						])
					]),
					H("section", um, [
						_[165] ||= H("header", { class: "panel-head" }, [H("div", { class: "number" }, "2"), H("div", null, [H("h3", null, "Training schedule"), H("p", null, "A run starts only after enough newly reviewed negatives accumulate.")])], -1),
						H("div", dm, [H("label", fm, [_[147] ||= H("span", null, "Run training", -1), I(H("select", { "onUpdate:modelValue": _[39] ||= (e) => F(J).autoForm.schedule_hours = e }, [..._[146] ||= [
							H("option", { value: 0 }, "Manually only", -1),
							H("option", { value: 6 }, "Every 6 hours", -1),
							H("option", { value: 12 }, "Every 12 hours", -1),
							H("option", { value: 24 }, "Every day", -1),
							H("option", { value: 48 }, "Every 2 days", -1),
							H("option", { value: 168 }, "Every week", -1)
						]], 512), [[
							ns,
							F(J).autoForm.schedule_hours,
							void 0,
							{ number: !0 }
						]])]), H("label", pm, [_[148] ||= H("span", null, "Minimum new negatives", -1), I(H("input", {
							"onUpdate:modelValue": _[40] ||= (e) => F(J).autoForm.minimum_new_negatives = e,
							min: "1",
							max: "10000",
							type: "number"
						}, null, 512), [[
							$o,
							F(J).autoForm.minimum_new_negatives,
							void 0,
							{ number: !0 }
						]])])]),
						H("div", mm, [
							H("div", hm, [
								H("button", {
									type: "button",
									class: k(["model-choice", { active: F(J).autoForm.train_microwakeword }]),
									"aria-pressed": F(J).autoForm.train_microwakeword,
									onClick: _[41] ||= (e) => F(J).autoForm.train_microwakeword = !F(J).autoForm.train_microwakeword
								}, [..._[149] ||= [
									H("i", null, "MWW", -1),
									H("span", null, [H("strong", null, "MicroWakeWord"), H("small", null, "Refresh the ESP32 and ESPHome model.")], -1),
									H("b", null, "✓", -1)
								]], 10, gm),
								H("button", {
									type: "button",
									class: k(["model-choice", { active: F(J).autoForm.train_openwakeword }]),
									"aria-pressed": F(J).autoForm.train_openwakeword,
									onClick: _[42] ||= (e) => F(J).autoForm.train_openwakeword = !F(J).autoForm.train_openwakeword
								}, [..._[150] ||= [
									H("i", null, "OWW", -1),
									H("span", null, [H("strong", null, "openWakeWord"), H("small", null, "Refresh the openWakeWord ONNX model.")], -1),
									H("b", null, "✓", -1)
								]], 10, _m),
								H("button", {
									type: "button",
									class: k(["model-choice", { active: ie.value }]),
									"aria-pressed": ie.value,
									onClick: me
								}, [..._[151] ||= [
									H("i", null, "NWW", -1),
									H("span", null, [H("strong", null, "NanoWakeWord"), H("small", null, "Refresh selected CNN and GRU models.")], -1),
									H("b", null, "✓", -1)
								]], 10, vm)
							]),
							ie.value ? (B(), V("div", ym, [H("div", bm, [_[152] ||= H("div", null, [H("strong", null, "NanoWakeWord architectures"), H("small", null, "Select either architecture or retrain both.")], -1), H("span", null, A(F(J).autoForm.train_nanowakeword_cnn && F(J).autoForm.train_nanowakeword_gru ? "2 selected" : "1 selected"), 1)]), H("div", xm, [H("button", {
								type: "button",
								class: k(["architecture-choice", { active: F(J).autoForm.train_nanowakeword_cnn }]),
								"aria-pressed": F(J).autoForm.train_nanowakeword_cnn,
								onClick: _[43] ||= (e) => F(J).autoForm.train_nanowakeword_cnn = !F(J).autoForm.train_nanowakeword_cnn
							}, [..._[153] ||= [
								H("i", null, "CNN", -1),
								H("span", null, [H("strong", null, "CNN"), H("small", null, "Recommended default with stronger recall.")], -1),
								H("b", null, "✓", -1)
							]], 10, Sm), H("button", {
								type: "button",
								class: k(["architecture-choice", { active: F(J).autoForm.train_nanowakeword_gru }]),
								"aria-pressed": F(J).autoForm.train_nanowakeword_gru,
								onClick: _[44] ||= (e) => F(J).autoForm.train_nanowakeword_gru = !F(J).autoForm.train_nanowakeword_gru
							}, [..._[154] ||= [
								H("i", null, "GRU", -1),
								H("span", null, [H("strong", null, "GRU"), H("small", null, "Recurrent model tuned for fewer false triggers.")], -1),
								H("b", null, "✓", -1)
							]], 10, Cm)])])) : G("", !0),
							oe.value.length ? (B(), V("section", wm, [
								H("header", Tm, [
									_[155] ||= H("div", { class: "hard-negative-icon" }, "−", -1),
									_[156] ||= H("div", null, [
										H("span", { class: "eyebrow" }, "Optional precision tuning"),
										H("strong", null, "Hard negative training"),
										H("small", null, "Keep near-miss protection consistent whenever Auto Training refreshes a model.")
									], -1),
									H("b", null, A(he(F(J).autoForm.generated_negative_phrases) ? `${he(F(J).autoForm.generated_negative_phrases)} phrase${he(F(J).autoForm.generated_negative_phrases) === 1 ? "" : "s"}` : "Optional"), 1)
								]),
								H("div", Em, [_[157] ||= H("span", null, "Applied to", -1), (B(), V(z, null, R([
									"MWW",
									"OWW",
									"NWW"
								], (e) => H("i", {
									key: e,
									class: k({ active: oe.value.includes(e) })
								}, A(e), 3)), 64))]),
								H("label", Dm, [
									_[158] ||= H("span", null, "Phrases to reject", -1),
									I(H("textarea", {
										"onUpdate:modelValue": _[45] ||= (e) => F(J).autoForm.generated_negative_phrases = e,
										rows: "4",
										placeholder: "One phrase per line"
									}, null, 512), [[$o, F(J).autoForm.generated_negative_phrases]]),
									_[159] ||= H("small", null, "One phrase per line. Saved with the schedule and synthesized for every selected model.", -1)
								]),
								F(wc)(F(J).autoForm.language) ? (B(), V("div", Om, [H("button", {
									type: "button",
									disabled: !F(J).autoForm.wake_phrase.trim() || F(Y)("suggest-scheduled-rejects"),
									onClick: _[46] ||= (e) => F(Ec)({ scheduled: !0 })
								}, A(F(Y)("suggest-scheduled-rejects") ? "Finding sound-alikes…" : "Add sound-alikes"), 9, km)])) : G("", !0),
								_[160] ||= H("footer", null, [H("span", null, "Reviewed false wakes still receive the strongest model weight."), H("strong", null, "The actual wake phrase is ignored automatically.")], -1)
							])) : G("", !0)
						]),
						!F(J).training.running && F(J).training.summary?.models?.length ? (B(), V("section", Am, [H("header", null, [
							H("div", { class: k(["summary-mark", F(J).training.summary.tone]) }, A(F(J).training.summary.tone === "success" ? "✓" : F(J).training.summary.tone === "error" ? "×" : "!"), 3),
							H("div", null, [
								_[161] ||= H("span", { class: "eyebrow" }, "Last completed run", -1),
								H("h4", null, A(F(J).training.summary.wake_word), 1),
								H("p", null, [W(A(F(J).training.summary.message), 1), F(J).training.summary.completed_at ? (B(), V(z, { key: 0 }, [W(" · " + A(F(Vc)(F(J).training.summary.completed_at)), 1)], 64)) : G("", !0)])
							]),
							H("span", { class: k(["pill", F(J).training.summary.tone]) }, A(F(J).training.summary.overall), 3)
						]), H("div", jm, [(B(!0), V(z, null, R(T.value, (e) => (B(), V("article", {
							key: `auto-${e.id}`,
							class: k(e.tone)
						}, [
							H("header", null, [H("div", null, [H("span", null, A(e.id.replaceAll("_", " ")), 1), H("strong", null, A(e.label), 1)]), H("b", null, A(e.rating), 1)]),
							H("p", null, A(e.message), 1),
							e.metrics?.length ? (B(), V("div", Mm, [(B(!0), V(z, null, R(e.metrics, (e) => (B(), V("span", { key: `${e.label}-${e.value}` }, [H("small", null, A(e.label), 1), H("strong", null, A(e.value), 1)]))), 128))])) : G("", !0)
						], 2))), 128))])])) : G("", !0),
						H("div", Nm, [
							H("article", null, [_[162] ||= H("span", null, "Pending negatives", -1), H("strong", null, A(Number(g.value.pending_negative_count || 0)), 1)]),
							H("article", null, [_[163] ||= H("span", null, "Next check", -1), H("strong", Pm, A(g.value.next_run_at ? F(Vc)(g.value.next_run_at) : "Manual"), 1)]),
							H("article", null, [_[164] ||= H("span", null, "Last training", -1), H("strong", Fm, A(g.value.last_train_finished_at ? F(Vc)(g.value.last_train_finished_at) : "Never"), 1)])
						])
					]),
					H("section", Im, [
						_[169] ||= H("header", { class: "panel-head" }, [H("div", { class: "number" }, "3"), H("div", null, [
							H("span", { class: "eyebrow" }, "Optional · Model updates"),
							H("h3", null, "Auto-training link"),
							H("p", null, "Automatically apply newly trained wake models. Satellite audio uploads do not need this link.")
						])], -1),
						H("div", Lm, [H("label", Rm, [
							_[166] ||= H("span", null, "Trainer public URL", -1),
							I(H("input", {
								"onUpdate:modelValue": _[47] ||= (e) => F(J).autoForm.advertised_base_url = e,
								type: "text",
								placeholder: "Auto-detect LAN address"
							}, null, 512), [[$o, F(J).autoForm.advertised_base_url]]),
							H("small", null, A(F(J).autoForm.advertised_base_url ? `Configured: ${F(J).autoForm.advertised_base_url}` : `Detected: ${F(J).auto.advertised_base_url || "unavailable"}`), 1)
						]), H("label", zm, [_[167] ||= H("span", null, "Tater URL", -1), I(H("input", {
							"onUpdate:modelValue": _[48] ||= (e) => F(J).autoForm.tater_url = e,
							type: "text"
						}, null, 512), [[$o, F(J).autoForm.tater_url]])])]),
						H("div", Bm, [
							H("span", { class: k(["pill", F(zs) ? "success" : ""]) }, A(F(zs) ? `Linked${F(J).auto.trainer_link?.tater_name ? ` · ${F(J).auto.trainer_link.tater_name}` : ""}` : "Not linked · optional"), 3),
							H("button", {
								type: "button",
								class: "button primary",
								disabled: F(Y)("auto"),
								onClick: ge
							}, A(F(zs) ? "Relink Tater" : "Link Tater"), 9, Vm),
							F(zs) ? (B(), V("button", {
								key: 0,
								type: "button",
								class: "button danger",
								disabled: F(Y)("auto"),
								onClick: _[49] ||= (...e) => F(lc) && F(lc)(...e)
							}, "Unlink", 8, Hm)) : G("", !0)
						]),
						H("div", Um, [H("label", null, [I(H("input", {
							"onUpdate:modelValue": _[50] ||= (e) => F(J).autoForm.notify_satellites = e,
							type: "checkbox"
						}, null, 512), [[es, F(J).autoForm.notify_satellites]]), _[168] ||= H("span", null, [H("strong", null, "Activate after successful training"), H("small", null, "Tater applies the new word globally.")], -1)])])
					]),
					H("section", Wm, [H("div", Gm, [
						H("button", {
							type: "button",
							class: "button primary",
							disabled: F(Y)("auto"),
							onClick: _[51] ||= (...e) => F(oc) && F(oc)(...e)
						}, "Save Auto Training", 8, Km),
						H("button", {
							type: "button",
							disabled: F(Y)("auto"),
							onClick: _[52] ||= (e) => F(sc)("review_now")
						}, "Review inbox now", 8, qm),
						H("button", {
							type: "button",
							disabled: F(Y)("auto") || F(J).training.running,
							onClick: _[53] ||= (e) => F(sc)("train_now")
						}, "Train now", 8, Jm),
						H("button", {
							type: "button",
							disabled: F(Y)("auto") || !F(zs),
							onClick: _[54] ||= (e) => F(sc)("notify_now")
						}, "Publish current word", 8, Ym)
					]), H("p", Xm, A(v.value), 1)])
				], 64)) : F(J).activeView === "captured" ? (B(), V(z, { key: 8 }, [
					H("section", Zm, [_[170] ||= H("div", null, [
						H("span", { class: "eyebrow" }, "Capture review"),
						H("h2", null, "Captured Audio"),
						H("p", null, "Listen to clips from your satellites and turn every real-world event into a better model.")
					], -1), H("span", { class: k(["pill hero-pill", F(J).captured.captured_count ? "warning" : ""]) }, A(F(J).captured.captured_count ? `${F(J).captured.captured_count} waiting` : "Inbox idle"), 3)]),
					H("section", Qm, [H("header", $m, [
						_[171] ||= H("div", { class: "number" }, "1", -1),
						_[172] ||= H("div", null, [H("h3", null, "Review queue"), H("p", null, "Approve good phrases, keep false positives as negatives, or discard noise.")], -1),
						H("button", {
							type: "button",
							disabled: F(Y)("captured"),
							onClick: _[55] ||= (e) => F(Xs)()
						}, A(F(Y)("captured") ? "Refreshing…" : "Refresh inbox"), 9, eh)
					]), H("div", th, [
						H("article", null, [_[173] ||= H("span", null, "Inbox", -1), H("strong", null, A(F(J).captured.captured_count), 1)]),
						H("article", null, [_[174] ||= H("span", null, "All-word negatives", -1), H("strong", null, A(F(J).captured.negative_count), 1)]),
						H("article", null, [_[175] ||= H("span", null, "All-word positives", -1), H("strong", null, A(F(J).captured.personal_count), 1)])
					])]),
					H("section", nh, [_[180] ||= H("header", { class: "panel-head" }, [H("div", { class: "number" }, "2"), H("div", null, [H("h3", null, "Listen + sort"), H("p", null, "Metadata remains visible so borderline detections are easy to understand.")])], -1), F(J).captured.items?.length ? (B(), V("div", ih, [(B(!0), V(z, null, R(F(J).captured.items, (e) => (B(), V("article", {
						key: e.capture_id || e.saved_as,
						class: "audio-card"
					}, [
						H("header", null, [H("div", null, [H("strong", null, A(e.original_name || e.saved_as), 1), H("small", null, A(F(Vc)(e.captured_at || e.received_at)) + " " + A(e.message || ""), 1)]), H("span", { class: k(["pill", F(Wc)(e).tone]) }, A(F(Wc)(e).label), 3)]),
						ye(e).length ? (B(), V("div", ah, [(B(!0), V(z, null, R(ye(e), (e) => (B(), V("span", { key: e }, A(e), 1))), 128))])) : G("", !0),
						H("div", { class: k(["capture-assignment", { unassigned: !e.review_wake_word }]) }, [H("label", null, [_[177] ||= H("span", null, "Train this clip for", -1), I(H("select", { "onUpdate:modelValue": (t) => e.review_wake_word = t }, [_[176] ||= H("option", { value: "" }, "Choose a saved wake word…", -1), (B(!0), V(z, null, R(F(J).wakeWordLibrary, (e) => (B(), V("option", {
							key: e.safe_word,
							value: e.safe_word
						}, A(e.phrase) + " · " + A(e.safe_word), 9, sh))), 128))], 8, oh), [[ns, e.review_wake_word]])]), H("span", { class: k(["pill", e.review_wake_word ? "success" : "warning"]) }, A(e.review_wake_word ? `Routed to ${e.review_wake_word}` : "Unassigned"), 3)], 2),
						e.transcript ? (B(), V("div", ch, [_[178] ||= H("b", null, "STT", -1), W(" " + A(e.transcript), 1)])) : G("", !0),
						e.auto_review_guided_transcript ? (B(), V("div", lh, [_[179] ||= H("b", null, "Guided wake check", -1), W(" " + A(e.auto_review_guided_transcript), 1)])) : G("", !0),
						H("audio", {
							controls: "",
							preload: "none",
							src: F(Gc)(e, "captured")
						}, null, 8, uh),
						H("footer", null, [H("span", null, A(e.saved_as) + " · " + A(F(Uc)(e.final_format)), 1), H("div", null, [
							H("button", {
								type: "button",
								disabled: F(Y)("review") || !e.review_wake_word,
								onClick: (t) => F(ec)(e, "approve_personal")
							}, "Add positive", 8, dh),
							H("button", {
								type: "button",
								disabled: F(Y)("review") || !e.review_wake_word,
								onClick: (t) => F(ec)(e, "mark_negative")
							}, "Mark negative", 8, fh),
							H("button", {
								type: "button",
								class: "button danger ghost",
								disabled: F(Y)("review"),
								onClick: (t) => F(ec)(e, "discard")
							}, "Discard", 8, ph)
						])])
					]))), 128))])) : (B(), V("div", rh, "No captured audio yet. Clips sent by satellites will appear here."))])
				], 64)) : F(J).activeView === "samples" || F(J).activeView === "trainer" && F(J).wizardStep === 1 ? (B(), V(z, { key: 9 }, [
					F(J).activeView === "samples" ? (B(), V("section", mh, [_[181] ||= H("div", null, [
						H("span", { class: "eyebrow" }, "Sample library"),
						H("h2", null, "Current Training Samples"),
						H("p", null, "Audit positives and negatives, trim recordings precisely, and import seed audio.")
					], -1), H("span", hh, A(F(Ns) + F(Ps)) + " total", 1)])) : G("", !0),
					H("section", gh, [
						H("header", _h, [
							_[184] ||= H("div", { class: "number" }, "1", -1),
							_[185] ||= H("div", null, [H("h3", null, "Saved samples"), H("p", null, "Personal clips are positives. Negative clips are false wakes and hard negatives.")], -1),
							H("div", vh, [H("button", {
								type: "button",
								class: k({ active: F(J).sampleBucket === "personal" }),
								onClick: _[56] ||= (e) => ue("personal")
							}, [_[182] ||= W("Personal ", -1), H("b", null, A(F(Ns)), 1)], 2), H("button", {
								type: "button",
								class: k({ active: F(J).sampleBucket === "negative" }),
								onClick: _[57] ||= (e) => ue("negative")
							}, [_[183] ||= W("Negative ", -1), H("b", null, A(F(Ps)), 1)], 2)])
						]),
						H("div", yh, [
							H("button", {
								type: "button",
								disabled: F(Y)("samples"),
								onClick: _[58] ||= (e) => F(Ys)()
							}, "Refresh", 8, bh),
							H("button", {
								type: "button",
								class: "button danger ghost",
								disabled: F(Y)("review") || F(Ns) === 0,
								onClick: _[59] ||= (e) => F(rc)("personal")
							}, "Clear positives", 8, xh),
							H("button", {
								type: "button",
								class: "button danger ghost",
								disabled: F(Y)("review") || F(Ps) === 0,
								onClick: _[60] ||= (e) => F(rc)("negative")
							}, "Clear negatives", 8, Sh)
						]),
						F(Rs).length ? (B(), V("div", wh, [(B(!0), V(z, null, R(m.value, (e) => (B(), V("article", {
							key: e.saved_as,
							class: "audio-card"
						}, [
							H("header", null, [H("div", null, [H("strong", null, A(e.saved_as), 1), H("small", null, A(be(e)), 1)]), H("div", Th, [e.trimmed ? (B(), V("span", Eh, "Trimmed")) : G("", !0), H("span", { class: k(["pill", F(J).sampleBucket === "personal" ? "success" : "error"]) }, A(F(J).sampleBucket === "personal" ? "Positive" : "Negative"), 3)])]),
							e.transcript ? (B(), V("div", Dh, [_[186] ||= H("b", null, "STT", -1), W(" " + A(e.transcript), 1)])) : G("", !0),
							e.auto_review_guided_transcript ? (B(), V("div", Oh, [_[187] ||= H("b", null, "Guided wake check", -1), W(" " + A(e.auto_review_guided_transcript), 1)])) : G("", !0),
							H("audio", {
								controls: "",
								preload: "none",
								src: F(Gc)(e, F(J).sampleBucket)
							}, null, 8, kh),
							H("footer", null, [H("span", null, A(F(Uc)(e.final_format)), 1), H("div", null, [
								H("button", {
									type: "button",
									onClick: (t) => fe(e, F(J).sampleBucket)
								}, "Trim", 8, Ah),
								e.trimmed ? (B(), V("button", {
									key: 0,
									type: "button",
									onClick: (t) => F(nc)(e, F(J).sampleBucket)
								}, "Revert", 8, jh)) : G("", !0),
								H("button", {
									type: "button",
									class: "button danger ghost",
									disabled: F(Y)("review"),
									onClick: (t) => F(tc)(e, F(J).sampleBucket)
								}, "Remove", 8, Mh)
							])])
						]))), 128))])) : (B(), V("div", Ch, "No " + A(F(J).sampleBucket) + " samples saved yet.", 1)),
						h.value > 1 ? (B(), V("div", Nh, [
							H("button", {
								type: "button",
								disabled: F(J).samplePage[F(J).sampleBucket] === 0,
								onClick: _[61] ||= (e) => F(J).samplePage[F(J).sampleBucket]--
							}, "Previous", 8, Ph),
							H("span", null, "Page " + A(F(J).samplePage[F(J).sampleBucket] + 1) + " of " + A(h.value), 1),
							H("button", {
								type: "button",
								disabled: F(J).samplePage[F(J).sampleBucket] >= h.value - 1,
								onClick: _[62] ||= (e) => F(J).samplePage[F(J).sampleBucket]++
							}, "Next", 8, Fh)
						])) : G("", !0)
					]),
					H("section", Ih, [
						_[189] ||= H("header", { class: "panel-head" }, [H("div", { class: "number" }, "2"), H("div", null, [H("h3", null, "Manual sample import"), H("p", null, "Optional seed recordings are normalized to the trainer’s required WAV format.")])], -1),
						H("label", Lh, [
							H("input", {
								ref_key: "uploadInput",
								ref: t,
								type: "file",
								multiple: "",
								accept: "audio/*,.wav,.mp3,.m4a,.flac,.ogg,.aac,.webm,.opus",
								onChange: _[63] ||= (...e) => F(Zs) && F(Zs)(...e)
							}, null, 544),
							_[188] ||= H("span", null, [H("strong", null, "Choose one or many audio files"), H("small", null, "WAV, MP3, M4A, FLAC, OGG, AAC, OPUS, and WEBM")], -1),
							H("b", null, A(F(J).selectedFiles.length ? `${F(J).selectedFiles.length} selected` : "Browse"), 1)
						]),
						H("button", {
							type: "button",
							class: "button primary",
							disabled: !F(J).session.safe_word || !F(J).selectedFiles.length || F(Y)("upload"),
							onClick: _[64] ||= (e) => F($s)(t.value)
						}, A(F(Y)("upload") ? "Uploading…" : "Upload selected samples"), 9, Rh),
						H("div", zh, [
							H("div", null, [H("strong", null, A(F(J).uploadLabel), 1), H("span", null, A(F(J).uploadProgress) + "%", 1)]),
							H("div", Bh, [H("i", { style: de({ width: `${F(J).uploadProgress}%` }) }, null, 4)]),
							H("small", null, A(F(J).uploadDetail), 1)
						])
					]),
					F(J).activeView === "trainer" ? (B(), V("div", Vh, [H("button", {
						type: "button",
						onClick: _[65] ||= (e) => F(J).wizardStep = 0
					}, "Back to phrase"), H("button", {
						type: "button",
						class: "primary",
						onClick: _[66] ||= (e) => F(J).wizardStep = 2
					}, [_[190] ||= W("Continue to models", -1), U($, { name: "next" })])])) : G("", !0)
				], 64)) : F(J).activeView === "data" ? (B(), V(z, { key: 10 }, [
					H("section", Hh, [_[191] ||= H("div", null, [
						H("span", { class: "eyebrow" }, "Local storage"),
						H("h2", null, "Data Management"),
						H("p", null, "See exactly what the trainer has downloaded, generated, recorded, and produced.")
					], -1), H("span", Uh, A(F(Hc)(F(J).managedData.total_size_bytes)) + " total", 1)]),
					(B(), V("section", Wh, [
						H("header", Gh, [
							_[192] ||= H("div", { class: "number storage-icon" }, "↗", -1),
							_[193] ||= H("div", null, [H("h3", null, "Data folder"), H("p", null, "Put recordings, datasets, model downloads, caches, training environments, and results on any Mac-compatible drive.")], -1),
							F(Ds) ? (B(), V("button", {
								key: 0,
								type: "button",
								disabled: F(J).training.running || F(Y)("data") || F(Y)("data-delete"),
								onClick: _[67] ||= (...e) => F(_c) && F(_c)(...e)
							}, "Change Folder…", 8, Kh)) : G("", !0)
						]),
						H("div", qh, [H("div", null, [_[194] ||= H("span", null, "Current location", -1), H("code", null, A(F(J).managedData.data_directory || "Loading…"), 1)]), F(Ds) ? (B(), V("span", Jh, "Mac app")) : (B(), V("span", Yh, "Open the Mac app to change"))]),
						_[195] ||= H("p", { class: "storage-hint" }, "Changing this folder safely stops the local trainer, copies and verifies the data, then restarts it. Keep an external drive connected whenever you use the trainer.", -1),
						F(J).training.running ? (B(), V("p", Xh, "Stop the active training session before changing the data folder.")) : G("", !0)
					])),
					H("section", Zh, [
						H("header", Qh, [
							_[196] ||= H("div", { class: "number" }, "i", -1),
							_[197] ||= H("div", null, [H("h3", null, "Trainer storage"), H("p", null, "Deleting an item is permanent. Required downloads and generated caches will be rebuilt the next time training needs them.")], -1),
							H("button", {
								type: "button",
								disabled: F(Y)("data") || F(Y)("data-delete"),
								onClick: _[68] ||= (e) => F(gc)()
							}, A(F(Y)("data") ? "Scanning…" : "Refresh sizes"), 9, $h)
						]),
						H("div", eg, [
							H("article", null, [_[198] ||= H("span", null, "Space used", -1), H("strong", tg, A(F(Hc)(F(J).managedData.total_size_bytes)), 1)]),
							H("article", null, [_[199] ||= H("span", null, "Files", -1), H("strong", null, A(Number(F(J).managedData.total_file_count || 0).toLocaleString()), 1)]),
							H("article", null, [_[200] ||= H("span", null, "Individual items", -1), H("strong", null, A(F(J).managedData.items.length), 1)])
						]),
						F(J).training.running ? (B(), V("p", ng, "Stop the active training session before deleting data.")) : G("", !0)
					]),
					(B(!0), V(z, null, R(D.value, (e, t) => (B(), V("section", {
						key: e.name,
						class: "panel data-panel"
					}, [H("header", rg, [H("div", ig, A(t + 1), 1), H("div", null, [H("h3", null, A(e.name), 1), H("p", null, A(e.items.length) + " separately managed item" + A(e.items.length === 1 ? "" : "s"), 1)])]), H("div", ag, [(B(!0), V(z, null, R(e.items, (e) => (B(), V("article", {
						key: e.id,
						class: k(["data-row", { empty: !e.file_count }])
					}, [
						H("div", og, [
							H("div", sg, [H("strong", null, A(e.label), 1), H("code", null, A(e.location), 1)]),
							H("small", null, A(e.description), 1),
							e.rebuild_note ? (B(), V("span", cg, A(e.rebuild_note), 1)) : G("", !0)
						]),
						H("div", lg, [H("strong", null, A(F(Hc)(e.size_bytes)), 1), H("span", null, A(Number(e.file_count || 0).toLocaleString()) + " file" + A(e.file_count === 1 ? "" : "s"), 1)]),
						H("button", {
							type: "button",
							class: "button danger ghost",
							disabled: !e.file_count || F(J).training.running || F(Y)("data") || F(Y)("data-delete"),
							onClick: (t) => F(vc)(e)
						}, A(F(Y)("data-delete") ? "Please wait…" : "Delete"), 9, ug)
					], 2))), 128))])]))), 128)),
					!F(Y)("data") && !F(J).managedData.items.length ? (B(), V("section", dg, "No managed trainer data was found.")) : G("", !0)
				], 64)) : G("", !0)
			], 64)) : (B(), V("div", Cf, [..._[79] ||= [H("span", { class: "spinner" }, null, -1), H("strong", null, "Connecting to the trainer…", -1)]]))]),
			F(J).initialized ? (B(), V("footer", fg, [H("span", pg, [
				U($, { name: "link" }),
				W(A(F(zs) ? "Tater linked" : "Local trainer"), 1),
				H("button", {
					type: "button",
					class: "text-button",
					onClick: ge
				}, A(F(zs) ? "Connection" : "Link Tater"), 1)
			]), _[201] ||= H("span", null, "Recordings, results, and every saved version stay with the word.", -1)])) : G("", !0),
			H("dialog", {
				ref_key: "trainingLogDialog",
				ref: r,
				class: "modal training-log-dialog",
				"aria-labelledby": "training-log-title",
				onClose: _[70] ||= (e) => F(J).consoleOpen = !1
			}, [H("header", mg, [_[202] ||= H("div", null, [H("h2", { id: "training-log-title" }, "Training log"), H("p", null, "Training continues while this window is closed.")], -1), H("div", hg, [o.value ? G("", !0) : (B(), V("button", {
				key: 0,
				type: "button",
				class: "console-follow",
				onClick: ce
			}, "Jump to latest")), H("button", {
				type: "button",
				autofocus: "",
				onClick: _[69] ||= (e) => r.value?.close()
			}, "Close")])]), H("pre", {
				ref_key: "consoleLog",
				ref: n,
				class: "console-log",
				tabindex: "0",
				"aria-label": "Live training output",
				onScrollPassive: se
			}, [(B(!0), V(z, null, R(x.value, (e, t) => (B(), V("span", {
				key: `${t}-${e}`,
				class: k(xe(e))
			}, A(e), 3))), 128))], 544)], 544),
			(B(), oa(Yn, { to: "body" }, [F(J).taterLinkOpen ? (B(), V("div", {
				key: 0,
				class: "modal-backdrop",
				onClick: _[74] ||= cs((e) => F(J).taterLinkOpen = !1, ["self"])
			}, [H("section", gg, [
				H("header", _g, [H("div", null, [
					_[203] ||= H("span", { class: "eyebrow" }, "Optional · Auto-training link", -1),
					H("h2", null, A(l.value ? "Tater linked" : "Link Tater"), 1),
					H("p", null, A(l.value ? "This trainer can securely publish wake-word updates." : "Enter the short-lived code shown in Tater Voice Settings."), 1)
				]), H("button", {
					type: "button",
					onClick: _[71] ||= (e) => F(J).taterLinkOpen = !1
				}, "Close")]),
				_[209] ||= H("p", { class: "workspace-note" }, "For model updates only. To send audio, set this trainer’s URL in Tater or the HA bridge. No link required.", -1),
				l.value ? (B(), V("div", vg, [
					_[204] ||= H("i", null, "✓", -1),
					H("strong", null, "Successfully linked" + A(F(J).auto.trainer_link?.tater_name ? ` to ${F(J).auto.trainer_link.tater_name}` : ""), 1),
					_[205] ||= H("span", null, "The private link key is stored locally and is never displayed.", -1)
				])) : (B(), V("div", yg, [
					H("label", bg, [_[206] ||= H("span", null, "Tater address", -1), I(H("input", {
						"onUpdate:modelValue": _[72] ||= (e) => s.value = e,
						type: "text"
					}, null, 512), [[$o, s.value]])]),
					H("label", xg, [_[207] ||= H("span", null, "Tater pairing code", -1), I(H("input", {
						id: "pairing-code",
						"onUpdate:modelValue": _[73] ||= (e) => c.value = e,
						class: "pairing-code",
						maxlength: "9",
						placeholder: "ABCD-EFGH",
						autocomplete: "off",
						onInput: _e
					}, null, 544), [[$o, c.value]])]),
					_[208] ||= H("small", null, "In Tater or the HA bridge, open the Auto-training link section.", -1),
					H("button", {
						type: "button",
						class: "button primary",
						disabled: F(Y)("link"),
						onClick: ve
					}, A(F(Y)("link") ? "Linking securely…" : "Link Tater"), 9, Sg)
				]))
			])])) : G("", !0)])),
			U(rl),
			U(no, { name: "toast" }, {
				default: kn(() => [F(J).toast.message ? (B(), V("div", {
					key: 0,
					class: k(["toast", F(J).toast.tone]),
					role: "status"
				}, A(F(J).toast.message), 3)) : G("", !0)]),
				_: 1
			})
		]));
	}
}), Dg = document.getElementById("trainer-app");
if (!Dg) throw Error("Missing #trainer-app mount point");
ms(Eg).mount(Dg);
//#endregion

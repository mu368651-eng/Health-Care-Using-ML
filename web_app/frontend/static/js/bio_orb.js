/**
 * Reactive 3D Risk Bio-Orb (Three.js + Custom GLSL Shader)
 * Single-object cinematic focus (inspired by Oryzo) with smooth shader
 * morphing across clinical specialties and risk states (inspired by IVRESS).
 * Automatically falls back to CSS holographic orb if WebGL or Three.js fails.
 */

(function (global) {
    "use strict";

    // Distinct harmonic profile per clinical specialty
    const SPECIALTY_PROFILES = {
        heart:        { colorA: 0xfb7185, colorB: 0xe11d48, speed: 1.45, freq: 3.1, amp: 0.14, beat: 1.0, pattern: "Cardio Pulse" },
        hypertension: { colorA: 0xfb923c, colorB: 0xf43f5e, speed: 1.25, freq: 2.8, amp: 0.12, beat: 0.65, pattern: "Pressure Wave" },
        kidney:       { colorA: 0x2dd4bf, colorB: 0x0ea5e9, speed: 0.9,  freq: 2.1, amp: 0.10, beat: 0.0, pattern: "Renal Flow" },
        diabetes:     { colorA: 0xfbbf24, colorB: 0xf97316, speed: 0.95, freq: 2.4, amp: 0.11, beat: 0.2, pattern: "Metabolic Drift" },
        liver:        { colorA: 0x34d399, colorB: 0x059669, speed: 0.8,  freq: 1.9, amp: 0.09, beat: 0.0, pattern: "Hepatic Calm" },
        stroke:       { colorA: 0xa78bfa, colorB: 0x6366f1, speed: 1.35, freq: 3.6, amp: 0.13, beat: 0.35, pattern: "Neural Synapses" },
        copd:         { colorA: 0x38bdf8, colorB: 0x818cf8, speed: 0.72, freq: 1.7, amp: 0.15, beat: 0.0, breath: 1.0, pattern: "Pulmonary Breath" }
    };

    const RISK_STATES = {
        idle:       null,
        evaluating: { speedMult: 2.25, ampMult: 1.35, glow: 1.35 },
        low:        { colorA: 0x34d399, colorB: 0x0d9488, speedMult: 0.85, ampMult: 0.85, glow: 1.05 },
        moderate:   { colorA: 0xfbbf24, colorB: 0xd97706, speedMult: 1.35, ampMult: 1.28, glow: 1.2 },
        high:       { colorA: 0xfb7185, colorB: 0xdc2626, speedMult: 1.95, ampMult: 1.65, glow: 1.45 }
    };

    const VERTEX_SHADER = `
        uniform float uTime;
        uniform float uFreq;
        uniform float uAmp;
        uniform float uBeat;
        uniform float uBreath;
        uniform float uRiskNorm;

        varying vec3 vNormal;
        varying vec3 vViewPos;
        varying float vDisp;

        void main() {
            vec3 p = position;
            float t = uTime;

            // Organic layered wave displacement
            float w1 = sin(p.x * uFreq + t * 1.4) * cos(p.y * uFreq - t * 1.1);
            float w2 = sin(p.z * (uFreq * 1.35) + t * 1.8) * 0.5;
            float wave = (w1 + w2) * uAmp;

            // Rhythmic cardiac lub-dub pulse (heart / hypertension / high risk)
            float phase = mod(t * (1.2 + uRiskNorm * 0.6), 1.0);
            float lub = exp(-pow((phase - 0.16) * 14.0, 2.0));
            float dub = exp(-pow((phase - 0.34) * 16.0, 2.0)) * 0.55;
            float beatDisp = (lub + dub) * uBeat * 0.085;

            // Calm pulmonary breathing expansion (COPD)
            float breathDisp = sin(t * 1.1) * 0.075 * uBreath;

            float totalDisp = wave + beatDisp + breathDisp;
            vDisp = totalDisp;

            vec3 displaced = p + normal * totalDisp;
            vec4 mvPosition = modelViewMatrix * vec4(displaced, 1.0);
            vViewPos = -mvPosition.xyz;
            vNormal = normalize(normalMatrix * normal);

            gl_Position = projectionMatrix * mvPosition;
        }
    `;

    const FRAGMENT_SHADER = `
        uniform vec3 uColorA;
        uniform vec3 uColorB;
        uniform float uGlow;

        varying vec3 vNormal;
        varying vec3 vViewPos;
        varying float vDisp;

        void main() {
            vec3 normal = normalize(vNormal);
            vec3 viewDir = normalize(vViewPos);

            // Fresnel rim lighting for crisp bio-glass look
            float fresnel = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.35);

            // Blend between primary and secondary specialty/risk colors
            float mixFactor = clamp(0.5 + vDisp * 3.8 + normal.y * 0.28, 0.0, 1.0);
            vec3 baseColor = mix(uColorB, uColorA, mixFactor);

            // Deep translucent core with luminous edge
            vec3 col = baseColor * (0.34 + fresnel * 1.25 * uGlow);
            col += vec3(0.95, 0.98, 1.0) * pow(fresnel, 4.2) * 0.55;

            float alpha = clamp(0.24 + fresnel * 0.72, 0.18, 0.94);
            gl_FragColor = vec4(col, alpha);
        }
    `;

    class RiskBioOrb {
        constructor(containerId, fallbackId) {
            this.container = document.getElementById(containerId);
            this.fallback = document.getElementById(fallbackId);
            this.ready = false;
            this.paused = false;
            this.specialty = "heart";
            this.riskState = "idle";
            this.riskNorm = 0.0;
            this.rafId = null;

            this.pointer = { x: 0, y: 0 };
            this.pointerTarget = { x: 0, y: 0 };

            // Z-depth room-transition warp state
            this.baseCameraZ = 3.85;
            this.warpProgress = 1.0; // 0..1 active warp, >=1 idle
            this.warpSpinVel = 0.0;

            this.reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

            if (!this.container) return;
            this.init();
        }

        init() {
            if (!global.THREE) {
                this.enableFallback();
                return;
            }

            try {
                const THREE = global.THREE;
                const width = this.container.clientWidth || 320;
                const height = this.container.clientHeight || 228;

                this.scene = new THREE.Scene();
                this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
                this.camera.position.z = 3.85;

                this.renderer = new THREE.WebGLRenderer({
                    antialias: true,
                    alpha: true,
                    powerPreference: "high-performance"
                });
                this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
                this.renderer.setSize(width, height);
                this.renderer.setClearColor(0x000000, 0);

                this.container.innerHTML = "";
                this.container.appendChild(this.renderer.domElement);

                // Root group for smooth mouse-parallax tilt
                this.rootGroup = new THREE.Group();
                this.scene.add(this.rootGroup);

                const profile = SPECIALTY_PROFILES[this.specialty];
                this.currentColorA = new THREE.Color(profile.colorA);
                this.currentColorB = new THREE.Color(profile.colorB);
                this.targetColorA = new THREE.Color(profile.colorA);
                this.targetColorB = new THREE.Color(profile.colorB);

                this.uniforms = {
                    uTime: { value: 0 },
                    uFreq: { value: profile.freq },
                    uAmp: { value: profile.amp },
                    uBeat: { value: profile.beat || 0 },
                    uBreath: { value: profile.breath || 0 },
                    uRiskNorm: { value: 0 },
                    uColorA: { value: this.currentColorA },
                    uColorB: { value: this.currentColorB },
                    uGlow: { value: 1.0 }
                };

                // Target physics params for smooth lerping
                this.targets = {
                    speed: profile.speed,
                    freq: profile.freq,
                    amp: profile.amp,
                    beat: profile.beat || 0,
                    breath: profile.breath || 0,
                    glow: 1.0,
                    riskNorm: 0.0
                };
                this.currentSpeed = profile.speed;

                // 1. Inner Living Shader Core
                const coreGeo = new THREE.IcosahedronGeometry(1.06, 5);
                const coreMat = new THREE.ShaderMaterial({
                    vertexShader: VERTEX_SHADER,
                    fragmentShader: FRAGMENT_SHADER,
                    uniforms: this.uniforms,
                    transparent: true,
                    depthWrite: false
                });
                this.coreMesh = new THREE.Mesh(coreGeo, coreMat);
                this.rootGroup.add(this.coreMesh);

                // 2. Geodesic Wireframe Shell
                const wireGeo = new THREE.IcosahedronGeometry(1.36, 1);
                this.wireMat = new THREE.MeshBasicMaterial({
                    color: profile.colorA,
                    wireframe: true,
                    transparent: true,
                    opacity: 0.16
                });
                this.wireMesh = new THREE.Mesh(wireGeo, this.wireMat);
                this.rootGroup.add(this.wireMesh);

                // 3. Delicate Orbital Particle Field
                const pCount = 96;
                const pPositions = new Float32Array(pCount * 3);
                for (let i = 0; i < pCount; i++) {
                    const radius = 1.56 + Math.random() * 0.58;
                    const theta = Math.random() * Math.PI * 2;
                    const phi = Math.acos(2 * Math.random() - 1);
                    pPositions[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
                    pPositions[i * 3 + 1] = radius * Math.sin(phi) * Math.sin(theta) * 0.72;
                    pPositions[i * 3 + 2] = radius * Math.cos(phi);
                }
                const pGeo = new THREE.BufferGeometry();
                pGeo.setAttribute("position", new THREE.BufferAttribute(pPositions, 3));
                this.particleMat = new THREE.PointsMaterial({
                    color: profile.colorA,
                    size: 0.042,
                    transparent: true,
                    opacity: 0.72,
                    blending: THREE.AdditiveBlending,
                    depthWrite: false
                });
                this.particles = new THREE.Points(pGeo, this.particleMat);
                this.rootGroup.add(this.particles);

                // 4. Precision Diagnostic Equatorial Ring
                const ringGeo = new THREE.TorusGeometry(1.68, 0.008, 8, 96);
                this.ringMat = new THREE.MeshBasicMaterial({
                    color: profile.colorB,
                    transparent: true,
                    opacity: 0.34
                });
                this.ringMesh = new THREE.Mesh(ringGeo, this.ringMat);
                this.ringMesh.rotation.x = Math.PI * 0.42;
                this.rootGroup.add(this.ringMesh);

                this.ready = true;
                if (this.fallback) this.fallback.classList.add("hidden");

                this.bindEvents();
                this.clock = new THREE.Clock();
                this.animate();
            } catch (err) {
                console.warn("Bio-Orb WebGL fallback active:", err);
                this.enableFallback();
            }
        }

        enableFallback() {
            this.ready = false;
            if (this.fallback) this.fallback.classList.remove("hidden");
        }

        bindEvents() {
            const stage = this.container.parentElement || this.container;
            stage.addEventListener("pointermove", (e) => {
                const rect = stage.getBoundingClientRect();
                const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
                const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
                this.pointerTarget.x = nx * 0.42;
                this.pointerTarget.y = ny * 0.28;
            });
            stage.addEventListener("pointerleave", () => {
                this.pointerTarget.x = 0;
                this.pointerTarget.y = 0;
            });

            window.addEventListener("resize", () => this.resize());
            document.addEventListener("visibilitychange", () => {
                this.paused = document.hidden;
                if (!this.paused && this.ready && !this.rafId) {
                    this.clock.getDelta();
                    this.animate();
                }
            });
        }

        resize() {
            if (!this.ready || !this.container) return;
            const width = this.container.clientWidth;
            const height = this.container.clientHeight;
            if (width <= 0 || height <= 0) return;
            this.camera.aspect = width / height;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(width, height);
        }

        setPaused(paused) {
            this.paused = paused;
            if (!paused && this.ready && !this.rafId) {
                this.resize();
                this.clock.getDelta();
                this.animate();
            }
        }

        setSpecialty(diseaseId, withWarp = false, direction = 1) {
            if (!SPECIALTY_PROFILES[diseaseId]) return;
            this.specialty = diseaseId;
            this.riskState = "idle";
            this.riskNorm = 0;
            this.applyTargets();
            if (withWarp) {
                this.triggerRoomWarp(direction);
            }
        }

        triggerRoomWarp(direction = 1) {
            if (this.reducedMotion) return;
            const dir = direction >= 0 ? 1 : -1;

            if (this.ready) {
                this.warpProgress = 0.0;
                this.warpSpinVel = dir * 4.2;
                // Transient luminous bloom as the orb morphs rooms
                this.uniforms.uGlow.value = Math.max(this.uniforms.uGlow.value, 1.55);
            } else if (this.fallback) {
                this.fallback.classList.remove("is-warping");
                void this.fallback.offsetWidth;
                this.fallback.classList.add("is-warping");
            }
        }

        setRiskState(state, percentage = 0) {
            this.riskState = RISK_STATES[state] !== undefined ? state : "idle";
            this.riskNorm = Math.max(0, Math.min(1, (percentage || 0) / 100));
            this.applyTargets();
        }

        getPatternLabel() {
            const profile = SPECIALTY_PROFILES[this.specialty] || SPECIALTY_PROFILES.heart;
            return profile.pattern;
        }

        applyTargets() {
            const profile = SPECIALTY_PROFILES[this.specialty] || SPECIALTY_PROFILES.heart;
            const risk = RISK_STATES[this.riskState];

            let colorA = profile.colorA;
            let colorB = profile.colorB;
            let speedMult = 1.0;
            let ampMult = 1.0;
            let glow = 1.0;

            if (risk) {
                if (risk.colorA !== undefined) colorA = risk.colorA;
                if (risk.colorB !== undefined) colorB = risk.colorB;
                speedMult = risk.speedMult || 1.0;
                ampMult = risk.ampMult || 1.0;
                glow = risk.glow || 1.0;
            }

            if (this.ready && global.THREE) {
                this.targetColorA.setHex(colorA);
                this.targetColorB.setHex(colorB);
            }

            this.targets = {
                speed: profile.speed * speedMult,
                freq: profile.freq + (this.riskState === "high" ? 0.5 : 0),
                amp: profile.amp * ampMult,
                beat: (profile.beat || 0) + (this.riskState === "high" ? 0.85 : 0),
                breath: profile.breath || 0,
                glow,
                riskNorm: this.riskNorm
            };
        }

        animate() {
            if (this.paused || !this.ready) {
                this.rafId = null;
                return;
            }

            this.rafId = requestAnimationFrame(() => this.animate());

            const dt = Math.min(this.clock.getDelta(), 0.05);
            const lerpRate = Math.min(dt * 4.0, 1.0);

            // Smoothly blend shader parameters and colors
            this.currentColorA.lerp(this.targetColorA, lerpRate);
            this.currentColorB.lerp(this.targetColorB, lerpRate);
            this.wireMat.color.copy(this.currentColorA);
            this.particleMat.color.copy(this.currentColorA);
            this.ringMat.color.copy(this.currentColorB);

            this.currentSpeed += (this.targets.speed - this.currentSpeed) * lerpRate;
            this.uniforms.uFreq.value += (this.targets.freq - this.uniforms.uFreq.value) * lerpRate;
            this.uniforms.uAmp.value += (this.targets.amp - this.uniforms.uAmp.value) * lerpRate;
            this.uniforms.uBeat.value += (this.targets.beat - this.uniforms.uBeat.value) * lerpRate;
            this.uniforms.uBreath.value += (this.targets.breath - this.uniforms.uBreath.value) * lerpRate;
            this.uniforms.uGlow.value += (this.targets.glow - this.uniforms.uGlow.value) * lerpRate;
            this.uniforms.uRiskNorm.value += (this.targets.riskNorm - this.uniforms.uRiskNorm.value) * lerpRate;

            const motionScale = this.reducedMotion ? 0.18 : 1.0;
            this.uniforms.uTime.value += dt * this.currentSpeed * motionScale;

            // Smooth Oryzo-style pointer tilt easing
            this.pointer.x += (this.pointerTarget.x - this.pointer.x) * Math.min(dt * 5.0, 1.0);
            this.pointer.y += (this.pointerTarget.y - this.pointer.y) * Math.min(dt * 5.0, 1.0);

            // Z-depth camera pull-back & push-in during specialty room shift
            if (this.warpProgress < 1.0) {
                this.warpProgress = Math.min(1.0, this.warpProgress + dt * 2.35);
                // Smooth bell curve: 0 -> 1 -> 0 over ~425ms
                const zPull = Math.sin(this.warpProgress * Math.PI);
                const easedPull = zPull * zPull;
                this.camera.position.z = this.baseCameraZ + easedPull * 0.72;
            } else {
                this.camera.position.z += (this.baseCameraZ - this.camera.position.z) * Math.min(dt * 6.0, 1.0);
            }

            // Damped rotational impulse on room shift
            this.warpSpinVel *= Math.exp(-dt * 5.2);

            this.rootGroup.rotation.y += dt * (0.2 + this.currentSpeed * 0.08 + this.warpSpinVel) * motionScale;
            this.rootGroup.rotation.x += (this.pointer.y - this.rootGroup.rotation.x) * Math.min(dt * 3.5, 1.0);
            this.rootGroup.rotation.z += (this.pointer.x * 0.35 - this.rootGroup.rotation.z) * Math.min(dt * 3.5, 1.0);

            this.wireMesh.rotation.y -= dt * 0.18 * motionScale;
            this.wireMesh.rotation.x += dt * 0.08 * motionScale;
            this.particles.rotation.y -= dt * 0.12 * motionScale;
            this.ringMesh.rotation.z += dt * 0.28 * motionScale;

            this.renderer.render(this.scene, this.camera);
        }
    }

    global.RiskBioOrb = RiskBioOrb;
})(window);

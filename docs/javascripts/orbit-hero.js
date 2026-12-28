/* Exact Keplerian 2-body visualization for the DiffOrb landing page.
 * Parameters match near-Earth asteroid 2025 BC10 (a = 1.189 au, e = 0.552)
 * against a 1.000 au circular reference orbit for Earth.
 */
(function () {
    "use strict";

    var A_AU = 1.1894;
    var ECC = 0.5522;
    var V_EARTH_KMS = 29.7847; // sqrt(GM_sun / 1 au) in km/s
    var PERIOD_RATIO = Math.pow(A_AU, 1.5); // T_nea / T_earth

    // SVG geometry in viewBox 0 0 380 230
    var FX = 228.0; // Sun focus x
    var FY = 112.0; // Sun focus y
    var SCALE = 80.0; // px per au
    var TILT = -0.34; // argument orientation in rad (~ -19.5 deg)
    var COS_T = Math.cos(TILT);
    var SIN_T = Math.sin(TILT);

    function solveKepler(M, e) {
        var E = M + e * Math.sin(M);
        for (var i = 0; i < 6; i++) {
            var f = E - e * Math.sin(E) - M;
            var fp = 1.0 - e * Math.cos(E);
            E -= f / fp;
        }
        return E;
    }

    function pointAtE(E) {
        var cosE = Math.cos(E);
        var sinE = Math.sin(E);
        var sqrtOneMinusE2 = Math.sqrt(1.0 - ECC * ECC);
        var xo = A_AU * (cosE - ECC);
        var yo = A_AU * sqrtOneMinusE2 * sinE;
        return {
            x: FX + SCALE * (xo * COS_T - yo * SIN_T),
            y: FY - SCALE * (xo * SIN_T + yo * COS_T),
        };
    }

    function bodyState(M) {
        var E = solveKepler(M, ECC);
        var cosE = Math.cos(E);
        var sinE = Math.sin(E);
        var sqrtOneMinusE2 = Math.sqrt(1.0 - ECC * ECC);

        // Distance in au and vis-viva velocity in km/s
        var r = A_AU * (1.0 - ECC * cosE);
        var v = V_EARTH_KMS * Math.sqrt(2.0 / r - 1.0 / A_AU);

        // Local arc-length derivative ds/dE in px/rad
        var dsdE =
            SCALE * A_AU * Math.hypot(sinE, sqrtOneMinusE2 * cosE) || 1.0;

        var pt = pointAtE(E);
        return { x: pt.x, y: pt.y, E: E, r: r, v: v, dsdE: dsdE };
    }

    function initOrbitHero() {
        var svg = document.getElementById("difforb-orbit-svg");
        if (!svg || svg.dataset.initialized === "1") {
            return;
        }
        svg.dataset.initialized = "1";

        var ellipsePath = svg.querySelector("#orbit-ellipse");
        var trailPath = svg.querySelector("#orbit-trail");
        var radiusLine = svg.querySelector("#orbit-radius");
        var velLine = svg.querySelector("#orbit-vel");
        var bodyDot = svg.querySelector("#orbit-body");
        var bodyHalo = svg.querySelector("#orbit-body-halo");
        var earthDot = svg.querySelector("#orbit-earth");
        var periTick = svg.querySelector("#orbit-peri");
        var aphTick = svg.querySelector("#orbit-aph");

        // Precompute full ellipse path in exact Keplerian coordinates
        var pts = [];
        var N = 144;
        for (var k = 0; k <= N; k++) {
            var E = (2.0 * Math.PI * k) / N;
            var xo = A_AU * (Math.cos(E) - ECC);
            var yo = A_AU * Math.sqrt(1.0 - ECC * ECC) * Math.sin(E);
            var sx = FX + SCALE * (xo * COS_T - yo * SIN_T);
            var sy = FY - SCALE * (xo * SIN_T + yo * COS_T);
            pts.push((k === 0 ? "M" : "L") + sx.toFixed(2) + "," + sy.toFixed(2));
        }
        ellipsePath.setAttribute("d", pts.join(" ") + " Z");

        // Place perihelion (E = 0) and aphelion (E = pi) markers
        var qState = bodyState(0.0);
        var QState = bodyState(Math.PI);
        if (periTick) {
            periTick.setAttribute("cx", qState.x.toFixed(2));
            periTick.setAttribute("cy", qState.y.toFixed(2));
        }
        if (aphTick) {
            aphTick.setAttribute("cx", QState.x.toFixed(2));
            aphTick.setAttribute("cy", QState.y.toFixed(2));
        }

        var reducedMotion =
            window.matchMedia &&
            window.matchMedia("(prefers-reduced-motion: reduce)").matches;

        // Visual period: 16 seconds per NEA revolution
        var OMEGA_M = (2.0 * Math.PI) / 16.0;
        var M0 = 0.52; // start near perihelion approach
        var EARTH0 = 0.95;
        var tStart = null;

        function render(elapsedSec) {
            var M = (M0 + OMEGA_M * elapsedSec) % (2.0 * Math.PI);
            var st = bodyState(M);

            bodyDot.setAttribute("cx", st.x.toFixed(2));
            bodyDot.setAttribute("cy", st.y.toFixed(2));
            bodyHalo.setAttribute("cx", st.x.toFixed(2));
            bodyHalo.setAttribute("cy", st.y.toFixed(2));

            radiusLine.setAttribute("x1", FX.toFixed(2));
            radiusLine.setAttribute("y1", FY.toFixed(2));
            radiusLine.setAttribute("x2", st.x.toFixed(2));
            radiusLine.setAttribute("y2", st.y.toFixed(2));

            // Curved forward arrow hugging the exact ellipse
            var leadPx = 10.0 + 0.14 * st.v;
            var arcPts = [];
            var arcSteps = 8;
            var curE = st.E;
            var stepPx = leadPx / arcSteps;
            var sqrtOneMinusE2 = Math.sqrt(1.0 - ECC * ECC);
            arcPts.push("M" + st.x.toFixed(2) + "," + st.y.toFixed(2));
            for (var s = 0; s < arcSteps; s++) {
                var dsdE =
                    SCALE *
                        A_AU *
                        Math.hypot(Math.sin(curE), sqrtOneMinusE2 * Math.cos(curE)) ||
                    1.0;
                curE += stepPx / dsdE;
                var ap = pointAtE(curE);
                arcPts.push("L" + ap.x.toFixed(2) + "," + ap.y.toFixed(2));
            }
            velLine.setAttribute("d", arcPts.join(" "));

            // Short fading trail along recent Kepler states
            var trailPts = [];
            var steps = 22;
            var dM = 0.036;
            for (var j = steps; j >= 0; j--) {
                var Mj = M - j * dM;
                if (Mj < 0) Mj += 2.0 * Math.PI;
                var sj = bodyState(Mj);
                trailPts.push(
                    (j === steps ? "M" : "L") + sj.x.toFixed(2) + "," + sj.y.toFixed(2)
                );
            }
            trailPath.setAttribute("d", trailPts.join(" "));

            // Earth on 1 au reference circle with exact period ratio
            var thetaE = EARTH0 + OMEGA_M * PERIOD_RATIO * elapsedSec;
            var ex = FX + SCALE * Math.cos(thetaE);
            var ey = FY - SCALE * Math.sin(thetaE);
            earthDot.setAttribute("cx", ex.toFixed(2));
            earthDot.setAttribute("cy", ey.toFixed(2));
        }

        render(0.0);
        if (reducedMotion) {
            return;
        }

        function tick(ts) {
            if (!document.body.contains(svg)) {
                return;
            }
            if (tStart === null) {
                tStart = ts;
            }
            render((ts - tStart) / 1000.0);
            window.requestAnimationFrame(tick);
        }

        window.requestAnimationFrame(tick);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initOrbitHero);
    } else {
        initOrbitHero();
    }
})();

// MTR 3 + NTE. Car numbers stay anchored to the FXD end even in reverse.
var MIN_CARS = 7;
var DINING_CAR = 6;
var crParts = {};
// Draw with the cars, not ANTE's separate stretch-texture pass. Model length
// is 1 block. The two end walls are at -12.5 and +12.5 in car-local space.
function gangwayPose(train, state, i) {
    var pose = new Matrices();
    if (!state.crStaticGangway) {
        try {
            var cars = train.lastWorldPose;
            if (cars && cars[i] && cars[i + 1]) {
                // Never change the matrices owned by the renderer.
                var r = cars[i].copy().asMoj().invertAffine().mul(cars[i + 1].asMoj());
                var x = r.m30() + 12.5 * r.m20();
                var y = r.m31() + 12.5 * r.m21();
                var z = r.m32() + 12.5 * r.m22();
                // Reject stale snapshots on spawn, teleport or resource reload.
                if (Math.abs(x) < 2 && Math.abs(y) < 1.5 && z < -12.55 && z > -16 && r.m22() > 0.5) {
                    var m = pose.last().asMoj();
                    // Average the end frames; shear along the gap and overlap the
                    // end walls just enough to cover the outside of a curve.
                    var pad = 0.08 + 0.61 * Math.abs(r.m02()) + 1.21 * Math.abs(r.m12());
                    m.m00((1 + r.m00()) / 2).m01(r.m01() / 2).m02(r.m02() / 2);
                    m.m10(r.m10() / 2).m11((1 + r.m11()) / 2).m12(r.m12() / 2);
                    m.m20(-x + pad * r.m20()).m21(-y + pad * r.m21()).m22(-12.5 - z + pad * (1 + r.m22()));
                    m.m30((x - pad * r.m20()) / 2).m31((y - pad * r.m21()) / 2).m32((z - 12.5 + pad * (1 - r.m22())) / 2);
                    return pose;
                }
            }
        } catch (err) {
            state.crStaticGangway = true;
            if (typeof print === 'function') print('[CR220J] Using fixed gangway: ' + err);
        }
    }
    pose = new Matrices();
    pose.translate(0, 0, -13);
    pose.last().scale(1, 1, 1.16);
    return pose;
}
function loadCR220J(path) {
    var groups = ModelManager.loadPartedRawModel(Resources.manager(), Resources.id(path), null);
    var keys = groups.keySet().iterator();
    while (keys.hasNext()) {
        var key = keys.next();
        var name = String(key);
        var part = groups.get(key);
        part.applyUVMirror(false, true);
        if (/_on$|_light$/.test(name)) part.setAllRenderType('light');
        if (/_inside$|_seating$/.test(name) || name === 'short_notice') part.setAllRenderType('interior');
        crParts[name] = ModelManager.uploadVertArrays(part);
    }
}
loadCR220J(crModelPath);
loadCR220J('mtr:cr220j/gangway.obj');

function carType(number, count) {
    if (count < MIN_CARS) return null;
    if (number === 1) return 'fxd';
    if (number === DINING_CAR) return 'ca';
    if (number === count) return 'kz';
    return 'ze';
}
function drawDoor(ctx, i, type, left, dir, open) {
    var name = type + '_door_' + (left ? 'l' : 'r') + (dir > 0 ? 'p' : 'n');
    var pose = new Matrices();
    if (open > 0) {
        var plug = Math.min(1, open / 0.05);
        var slide = Math.min(1, Math.max(0, (open - 0.05) / 0.45));
        slide = slide * slide * (3 - 2 * slide);
        pose.translate((left ? 1 : -1) * plug * 1.01 / 16, 0, dir * slide * 15 / 16);
    }
    ctx.drawCarModel(crParts[name], i, pose);
}
function render(ctx, state, train) {
    var count = train.trainCars();
    if (count < MIN_CARS) {
        // Client resource packs cannot change the siding's server-side car count.
        for (var k = 0; k < count; k++) ctx.drawCarModel(crParts.short_notice, k, null);
        return;
    }
    var reversed = train.isReversed();
    var detail = train.shouldRenderDetail();
    var value = train.doorValue();
    for (var i = 0; i < count; i++) {
        var type = carType(i + 1, count);
        ctx.drawCarModel(crParts[type + '_body'], i, null);
        ctx.drawCarModel(crParts[type + '_inside'], i, null);
        if (type !== 'fxd') {
            ctx.drawCarModel(crParts[type + '_light'], i, null);
            if (detail) ctx.drawCarModel(crParts[type + '_seating'], i, null);
            var left = train.doorLeftOpen[i] ? value : 0;
            var right = train.doorRightOpen[i] ? value : 0;
            drawDoor(ctx, i, type, true, -1, left);
            drawDoor(ctx, i, type, false, -1, right);
            if (type === 'ze') {
                drawDoor(ctx, i, type, true, 1, left);
                drawDoor(ctx, i, type, false, 1, right);
            }
        }
        if (type === 'fxd' || type === 'kz') {
            var leading = (type === 'fxd') !== reversed;
            ctx.drawCarModel(crParts[type + '_headlight_' + (leading ? 'on' : 'off')], i, null);
            ctx.drawCarModel(crParts[type + '_taillight_' + (leading ? 'off' : 'on')], i, null);
        }
        if (i < count - 1) {
            var joint = gangwayPose(train, state, i);
            ctx.drawCarModel(crParts.gangway_shell, i, joint);
            ctx.drawCarModel(crParts.gangway_inside, i, joint);
        }
    }
}

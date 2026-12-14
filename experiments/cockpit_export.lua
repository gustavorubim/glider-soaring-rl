-- Read-only XCSoar Lua logger. Writes to XCSoar's own log at 1 Hz.
-- Run only on sanitized simulator data. Includes position and settings.
local sequence = 0
xcsoar.timer.new(1, function(timer)
    local b, s = xcsoar.blackboard, xcsoar.settings
    local location = b.location or {}
    local function cell(v)
        if v == nil then return "" end
        return tostring(v)
    end
    local row = {
        "PILOT1", cell(sequence), cell(b.clock), cell(b.time),
        cell(location.latitude), cell(location.longitude),
        cell(b.altitude), cell(b.ground_speed), cell(b.track),
        cell(b.air_speed), cell(b.heading), cell(b.bank_angle),
        cell(b.total_energy_vario), cell(b.netto_vario),
        cell(s.mc), cell(s.bugs), cell(s.ballast), "END"
    }
    print(table.concat(row, ","))
    sequence = sequence + 1
end)

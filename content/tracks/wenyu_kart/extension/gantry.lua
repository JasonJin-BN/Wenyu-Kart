-- Wenyu: timing data for the local driver. Built-in vector glyphs, no font dependencies.
local fg=rgbm(0.94,0.98,1,1)
local green=rgbm(0.22,1,0.62,1)
local amber=rgbm(1,0.72,0.20,1)
local function rect(x,y,w,h,c) display.rect{pos=vec2(x,y),size=vec2(w,h),color=c} end
local digits={['0']='abcdef',['1']='bc',['2']='abdeg',['3']='abcdg',['4']='bcfg',['5']='acdfg',['6']='acdefg',['7']='abc',['8']='abcdefg',['9']='abcdfg',['-']='g'}
local seg={a={6,0,52,12},b={52,6,12,53},c={52,69,12,53},d={6,116,52,12},e={0,69,12,53},f={0,6,12,53},g={6,58,52,12}}
local letters={L={16,16,16,16,16,16,31},A={14,17,17,31,17,17,17},S={15,16,16,14,1,1,30},T={31,4,4,4,4,4,4},B={30,17,17,30,17,17,30},E={31,16,16,30,16,16,31},I={31,4,4,4,4,4,31},M={17,27,21,21,17,17,17},P={30,17,17,30,16,16,16}}
local function title(text,x,c)
 for i=1,#text do
  local glyph=letters[text:sub(i,i)]
  if glyph then for r,v in ipairs(glyph) do for j=0,4 do
   if math.floor(v/2^(4-j))%2==1 then rect(x+j*6,25+(r-1)*6,6,6,c) end
  end end end
  x=x+41
 end
end
local function number(text,x,col)
 for k=1,#text do
  local char=text:sub(k,k)
  if char==':' or char=='.' then
   if char==':' then rect(x+4,121,14,14,col) end
   rect(x+4,char==':' and 176 or 207,14,14,col);x=x+29
  else
   for letter in (digits[char] or 'g'):gmatch('.') do
    local r=seg[letter];rect(x+r[1],94+r[2],r[3],r[4],col)
   end
   x=x+79
  end
 end
end
local function validTime(t)
 return type(t)=='number' and t==t and t>0 and t<5999999.5
end
local function lap(t)
 if not validTime(t) then return '--:--.---' end
 t=math.floor(t+0.5)
 return string.format('%02d:%02d.%03d',math.floor(t/60000),math.floor(t/1000)%60,t%1000)
end
local function localTime()
 if type(os)~='table' or type(os.date)~='function' then return '--:--:--' end
 local ok,value=pcall(os.date,'%H:%M:%S')
 if not ok or type(value)~='string' then return '--:--:--' end
 local h,m,s=value:match('^(%d%d):(%d%d):(%d%d)$')
 if not h or tonumber(h)>23 or tonumber(m)>59 or tonumber(s)>59 then return '--:--:--' end
 return value
end
-- Official sources:
-- acc-lua-sdk/common/ac_state.lua: ac.getCar is a table with __call.
-- app-csp-defaults/RGBControl/src/conditions.lua: previousLapTimeMs is LAST,
-- bestLapTimeMs is the driver's official BEST; sim.bestLapTimeMs is global.
-- Never substitute lapTimeMs (in progress), guess aliases/units, integrate dt,
-- or detect crossings here: a culled display can skip entire laps.
local timing={}
local function clearTiming() timing={} end
local function field(state,key)
 local ok,value=pcall(function() return state[key] end)
 if ok then return value end -- Missing fields on older FFI structs can throw.
end
-- CSP can restart the same session without changing its index or lap count.
-- Optional on older builds; polling below also detects observable resets.
pcall(function() ac.onSessionStart(clearTiming) end)
local function officialTimes()
 -- Do not type-test this API: callable tables and cdata are valid functions.
 local ok,car=pcall(function() return ac.getCar(0) end)
 if not ok or car==nil then clearTiming();return nil,nil end
 local simOK,sim=pcall(function() return ac.getSim() end)
 if not simOK then sim=nil end
 local session=field(sim,'currentSessionIndex')
 local kind=field(sim,'raceSessionType')
 local start=field(sim,'timeToSessionStart')
 if type(start)~='number' or start~=start then start=nil end
 -- Both counters are official, but can differ on an out-lap. Compare each
 -- only with itself; neither is used to manufacture a completed lap time.
 local count=field(car,'lapCount')
 local sessionCount=field(car,'sessionLapCount')
 if type(count)~='number' or count~=count then count=nil end
 if type(sessionCount)~='number' or sessionCount~=sessionCount then sessionCount=nil end
 local reset=(session~=nil and timing.session~=nil and session~=timing.session)
  or (kind~=nil and timing.kind~=nil and kind~=timing.kind)
  or (start and timing.start and start>timing.start+1000)
  or (count and timing.count and count<timing.count)
  or (sessionCount and timing.sessionCount and sessionCount<timing.sessionCount)
 local advanced=(count and timing.count and count>timing.count)
  or (sessionCount and timing.sessionCount and sessionCount>timing.sessionCount)
 if reset then clearTiming()
 elseif advanced then timing.last=nil end -- Wait for the new official result.
 local previous=field(car,'previousLapTimeMs')
 local best=field(car,'bestLapTimeMs')
 -- An explicitly empty official snapshot must not revive a previous session.
 if previous==0 and best==0 then timing.last=nil;timing.best=nil end
 if validTime(previous) then timing.last=previous end
 -- Never promote LAST to BEST, even if LAST is faster: it might be invalid.
 -- A positive official BEST also replaces a cache after an official correction.
 if validTime(best) then timing.best=best end
 timing.session=session or timing.session;timing.kind=kind or timing.kind
 timing.start=start or timing.start;timing.count=count or timing.count
 timing.sessionCount=sessionCount or timing.sessionCount
 return timing.last,timing.best
end
function update(dt)
 local previous,bestTime=officialTimes()
 local last=lap(previous);local best=lap(bestTime)
 local time=localTime()
 rect(0,0,2048,256,rgbm(.018,.028,.043,1))
 for _,x in ipairs({712,1426}) do rect(x,25,4,200,rgbm(.18,.22,.25,1)) end
 title('LAST LAP',51,fg);title('BEST LAP',762,green);title('TIME',1487,amber)
 number(last,51,fg);number(best,762,green);number(time,1487,amber)
end

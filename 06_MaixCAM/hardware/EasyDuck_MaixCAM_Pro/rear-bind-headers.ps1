param([string]$Window='411ab27e-1156-4cd0-9fdd-3a8d24c10833')
$ErrorActionPreference='Stop'
$e="$env:USERPROFILE\.local\bin\easyeda.exe"; $pcb='23c5256d99aa8861'; $common=@('--window',$Window,'--doc',$pcb)
function E([string[]]$a) { $s=& $e @a; if ($LASTEXITCODE) { throw "$a $s" }; $o=$s|ConvertFrom-Json; if (!$o.ok) {throw "$a $s"}; $o }
$b=(gc "$PSScriptRoot\PCB-rear-first-placement.json" -Raw|ConvertFrom-Json).components
$refs=@{J6='2ad4954ab4e84d4b9669d81f058f0e9a';J1='e69216a0f1d64f67b3c35e5bc74cee9a';J2='8a849e89fbcc43b3bbc24951d674425e';J10='8a849e89fbcc43b3bbc24951d674425e'}
$sch=@{}
foreach($name in ('rear-sch-7997ca34748db440-after.json','rear-sch-432d64cc00b9a43e.json','rear-sch-1f1beee7d10234d3.json')){foreach($c in (gc "$PSScriptRoot\$name" -Raw|ConvertFrom-Json).result.components){$sch[$c.designator]=$c}}
if($sch.J6.pins[0].net -ne 'GND' -or $sch.J6.pins[1].net -ne '+6V_SERVO'){throw 'J6 pin mapping'}
& $e sch save --window $Window --doc 7997ca34748db440
foreach($name in ('J6','J1','J2','J10')){
    $c=$b|? designator -eq $name; $s=$sch[$name]; if(!$s.uniqueId){throw "No confirmed twin for $name"}
    $nets=[ordered]@{}; foreach($pin in $s.pins){if($pin.net){$nets[[string]$pin.number]=$pin.net}}
    $x=$c.x; $y=$c.y; $r=$c.rotation
    if($name -eq 'J6'){$x=54.0/.0254;$y=39.0/.0254;$r=270}
    (E (@('pcb','delete','--ids',$c.primitiveId)+$common)).result | ConvertTo-Json -Compress
    $got=E (@('pcb','add-component','--library','0819f05c4eef4c71ace90d822a990e87','--uuid',$refs[$name],'--designator',$name,'--unique-id',$s.uniqueId,'--x',$x,'--y',$y,'--rotation',$r,'--layer',$c.layer,'--nets',($nets|ConvertTo-Json -Compress))+$common)
    if(!$got.result.bindingVerified){throw "$name missing binding"}; $got.result | ConvertTo-Json -Compress
}
& $e pcb save @common
& $e doc reload @common
& $e pcb dump @common --out "$PSScriptRoot\PCB-rear-second-placement.json" --no-rules

param([Parameter(Mandatory)][string]$Window)
$ErrorActionPreference='Stop'
$e="$env:USERPROFILE\.local\bin\easyeda.exe"
$doc='23c5256d99aa8861'
$common=@('--window',$Window,'--doc',$doc)
function Invoke-Eda([string[]]$ArgsList) {
    $output=& $e @ArgsList
    if ($LASTEXITCODE) { throw "EasyEDA command failed: $ArgsList $output" }
    return $output | ConvertFrom-Json
}
$old=Get-Content "$PSScriptRoot\PCB-before-mechanical-only.json" -Raw|ConvertFrom-Json
$live=Get-Content "$PSScriptRoot\PCB-rear-servo-probe.json" -Raw|ConvertFrom-Json
$parts=@{}
Get-ChildItem "$PSScriptRoot\rear-sch-*.json"|ForEach-Object {
    $read=Get-Content -LiteralPath $_.FullName -Raw|ConvertFrom-Json
    if(!$read.ok){throw $_.FullName}
    foreach($item in $read.result.components){if($item.designator -and $item.supplierId){$parts[$item.designator]=$item}}
}
$original=Get-Content "$PSScriptRoot\library.json" -Raw|ConvertFrom-Json -AsHashtable
$ext=@{
 J11='a3175bda6b8e4356bd61712b8d3258f8'; J12='0ce0cf0af98a41bfbafebf980ab04c4e'; J13='992f177705e242b185d44ec488ed83e0'; J14='992f177705e242b185d44ec488ed83e0';
 U3='403565c658744ae69f64b217c610fa7e'; R5='fc38f436091b49a696be03a7955956ed'; R6='fc38f436091b49a696be03a7955956ed'; R7='7696e5ef97934e7985ae08c81ed833f2';
 C5='5ba2c29884d34abf94f7673e638ea610'; C6='5ba2c29884d34abf94f7673e638ea610'; C7='5ba2c29884d34abf94f7673e638ea610'; C8='96b39256cc3f4d80bd3b503deb4f3328'; C9='8c1f4a9e9d204b148b36ce719c891bd1';
}
$plan=[ordered]@{
 J3=@(7.3,13.4,90,2); J4=@(7.3,23.4,90,2); J5=@(7.3,33.4,90,2);
 J6=@(53.5,38.0,90,2); J7=@(9.7,38.0,0,1); J8=@(18.5,39.1,0,2); J9=@(44.4,39.1,0,2);
 J11=@(33.5,43.0,0,2); J12=@(32.5,5.0,180,2); J13=@(39,26.5,0,2); J14=@(51,20.4,0,2);
 U1=@(14.5,18.4,0,2); C1=@(14.5,21.5,0,2); R1=@(10.3,10.2,0,2); R2=@(10.5,17.9,0,2); R3=@(13.1,24.2,0,2); R4=@(17.8,17.7,0,2);
 C2=@(19.0,29.0,0,2); U2=@(15,35.4,0,2); C3=@(12.2,35.8,0,2); C4=@(18.7,35.4,0,2);
 U3=@(32.5,13,0,2); R7=@(32,18.1,0,2); C5=@(40.4,13.5,0,2); C6=@(40.4,16.2,0,2); C7=@(40.4,19.0,0,2); C8=@(36.4,12.8,90,2); C9=@(28.5,12.9,90,2);
 R5=@(30.6,37.9,0,2); R6=@(35.9,37.9,0,2)
}
$plan | ConvertTo-Json -Depth 4 | Set-Content "$PSScriptRoot\rear-placement-mm.json" -Encoding utf8
$servo=@{uuid='49962a33143a44c794864ea4664437b2';libraryUuid='0819f05c4eef4c71ace90d822a990e87'}
$patch=@{x=$plan.J3[0]/.0254;y=$plan.J3[1]/.0254;rotation=$plan.J3[2]}|ConvertTo-Json -Compress
$r=Invoke-Eda (@('pcb','modify','--id',($live.components | Where-Object designator -eq 'J3').primitiveId,'--patch',$patch)+$common)
$r | ConvertTo-Json -Depth 6 -Compress
foreach($ref in $plan.Keys){
    if($ref -eq 'J3'){continue}
    $sch=$parts[$ref]
    if(!$sch.uniqueId){throw "No schematic twin for $ref"}
    $entry=if($ref -in ('J4','J5')){$servo}elseif($ref -eq 'R1'){@{uuid='';libraryUuid='0819f05c4eef4c71ace90d822a990e87'}}elseif($ext.ContainsKey($ref)){@{uuid=$ext[$ref];libraryUuid='0819f05c4eef4c71ace90d822a990e87'}}else{$original[$ref]}
    if(!$entry.uuid -or ($entry.lcsc -and $entry.lcsc -ne $sch.supplierId)){
        $entry=(Invoke-Eda @('lib','search','--window',$Window,'--query',$sch.supplierId,'--limit','2')).result.components[0]
    }
    if(!$entry.uuid){throw "No verified device for $ref ($($sch.supplierId))"}
    $nets=[ordered]@{}
    foreach($pin in $sch.pins){if($pin.net){$nets[[string]$pin.number]=$pin.net}}
    $coords=$plan[$ref]
    $result=Invoke-Eda (@('pcb','add-component','--library',$entry.libraryUuid,'--uuid',$entry.uuid,'--designator',$ref,'--unique-id',$sch.uniqueId,'--x',($coords[0]/.0254),'--y',($coords[1]/.0254),'--rotation',$coords[2],'--layer',$coords[3],'--nets',($nets|ConvertTo-Json -Compress))+$common)
    if(!$result.ok -or !$result.result.bindingVerified){throw "$ref $($result|ConvertTo-Json -Compress -Depth 5)"}
    "$ref $($result.result.assignedNets)/$($nets.Count) nets, $($result.result.primitiveId)"
}
& $e pcb save @common
& $e doc reload --window $Window --doc $doc
& $e pcb dump @common --out "$PSScriptRoot\PCB-rear-first-placement.json" --no-rules

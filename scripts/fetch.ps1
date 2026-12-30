$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force data | Out-Null
foreach ($file in 'training','annotations') {
  if (!(Test-Path "data/$file.zip")) {
    curl.exe -fLsS --retry 3 "https://physionet.org/files/challenge-2016/1.0.0/$file.zip" -o "data/$file.part"
    if ($LASTEXITCODE) { throw "Could not download $file" }
    Move-Item -LiteralPath "data/$file.part" -Destination "data/$file.zip"
  }
  $hash = (Get-FileHash "data/$file.zip").Hash
  if ($hash -ne @{training='E750FBFD0CA60288F44EB45E4065B356DEFB821F249BAA28B8CB02B576AE6DCB';annotations='142E265049E33136F9D9DA6886A88F0A2401BE674988AA6A6CFAEF7FF55A1F0B'}[$file]) {
    throw "Archive differs from the verified local release. Check $file before importing."
  }
  tar.exe -xf "data/$file.zip" -C data
  if ($LASTEXITCODE) { throw "Invalid archive" }
}

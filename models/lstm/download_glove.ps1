param([string]$ArchivePath)

$ErrorActionPreference = 'Stop'
$assetDirectory = Join-Path $PSScriptRoot 'assets'
$vectorPath = Join-Path $assetDirectory 'glove.6B.300d.txt'
$downloadedArchivePath = Join-Path $assetDirectory 'glove.6B.zip'
$downloadedTemporaryArchive = $false

if (Test-Path -LiteralPath $vectorPath) {
    throw "GloVe vectors already exist at $vectorPath; remove them only if you intend to replace them."
}
New-Item -ItemType Directory -Path $assetDirectory -Force | Out-Null

try {
    if ($ArchivePath) {
        $archiveToRead = (Resolve-Path -LiteralPath $ArchivePath).Path
    }
    else {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $downloadedTemporaryArchive = $true
        Invoke-WebRequest -Uri 'https://nlp.stanford.edu/data/glove.6B.zip' -OutFile $downloadedArchivePath
        $archiveToRead = $downloadedArchivePath
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [System.IO.Compression.ZipFile]::OpenRead($archiveToRead)
    try {
        $entry = $archive.Entries | Where-Object { $_.FullName -eq 'glove.6B.300d.txt' } | Select-Object -First 1
        if ($null -eq $entry) { throw 'The Stanford GloVe archive did not contain glove.6B.300d.txt.' }
        $inputStream = $entry.Open()
        $outputStream = [System.IO.File]::Create($vectorPath)
        try { $inputStream.CopyTo($outputStream) }
        finally { $outputStream.Dispose(); $inputStream.Dispose() }
    }
    finally { $archive.Dispose() }
}
finally {
    if ($downloadedTemporaryArchive -and (Test-Path -LiteralPath $downloadedArchivePath)) {
        Remove-Item -LiteralPath $downloadedArchivePath -Force
    }
}
Write-Output "Installed GloVe vectors at $vectorPath"

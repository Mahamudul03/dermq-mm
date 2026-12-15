$ErrorActionPreference = "Stop"
$docxPath = (Resolve-Path "C:\Users\User\.gemini\antigravity\scratch\turboq-link\paper\TurboQ_Link_CIBM_Manuscript.docx").Path
$pdfPath = "C:\Users\User\.gemini\antigravity\scratch\turboq-link\paper\TurboQ_Link_CIBM_Manuscript.pdf"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($docxPath, $false, $true)
    $doc.SaveAs([ref]$pdfPath, [ref]17)  # 17 = wdFormatPDF
    $doc.Close($false)
}
finally {
    $word.Quit()
}
Write-Host "Exported PDF cleanly to $pdfPath"

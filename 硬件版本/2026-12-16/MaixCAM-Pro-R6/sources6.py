from base6 import *
import urllib.request,concurrent.futures
import pymupdf as fitz
base=here/'tmp/pdfs';base.mkdir(exist_ok=True,parents=True)
links={'C2692921':"https://atta.szlcsc.com/upload/public/pdf/source/20250401/FF0B2EF5B31106388F28E532ECCD4B84.pdf",'C852877':"https://atta.szlcsc.com/upload/public/pdf/source/20250609/0E6D5617EADA80FA3B707391883DF2D5.pdf",'C48970311':"https://atta.szlcsc.com/upload/public/pdf/source/20260104/8F59E9254101E2AF7521A3116AE1640F.pdf",'C50204':'https://www.bourns.com/docs/product-datasheets/3224.pdf','C7420591':'https://datasheet.lcsc.com/datasheet/pdf/98772decf8eb1176994103357d65031c.pdf?productCode=C7420591','C427230':'https://api.pim.na.industrial.panasonic.com/file_stream/main/fileversion/4220','C307331':'https://www1.futureelectronics.com/doc/Samsung%20Electro-Mechanics/CL05B104KB54PNC.pdf','HS-family':'https://datasheet.lcsc.com/datasheet/pdf/c90dce42238d97316a57ab9eb6165f1d.pdf?productCode=C48970315'}
def fetch(k):
 url=links[k];dest=base/(k+'.pdf')
 try:
  if not dest.exists():
   buf=urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15).read()
   if not buf.startswith(b'%PDF'):print(k,'no pdf',len(buf));return
   dest.write_bytes(buf)
  doc=fitz.open(dest)
  data='\n'.join('===p %d===\n'%(j+1)+p.get_text()for j,p in enumerate(doc));dest.with_suffix('.txt').write_text(data,'utf-8')
  print(k,len(doc),len(data),[j+1 for j,p in enumerate(doc)if '4250'in p.get_text()])
 except Exception as e:print(k,type(e).__name__,str(e)[:55])
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(5)as pool:list(pool.map(fetch,links))


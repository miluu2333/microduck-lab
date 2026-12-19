from pathlib import Path
p=Path('verifyweb.cjs');s=p.read_text("utf-8-sig")
for orig,new in [["deviceScaleFactor:1,offline","deviceScaleFactor:1.6,offline"],["  const a=page.locator('article.focus svg')","  await page.getByRole('button',{name:'放大一档'}).click()\n  assert.ok(await page.evaluate(()=>document.querySelector('.focus svg').viewBox.baseVal.width<47))\n  await page.getByRole('button',{name:'显示全板'}).click()\n  const a=page.locator('article.focus svg')"],["  await page.screenshot({path:'交付/四层布线.png',fullPage:true})","  await page.locator('main').screenshot({path:'交付/四层布线.png'})\n  await page.evaluate(()=>{document.body.classList.remove('print');selectNet('+7V4_SERVO')})\n  await page.waitForTimeout(300)\n  await page.locator('#sheet').screenshot({path:'交付/舵机供电.png'})"]]:
 if orig not in s:raise Exception(orig)
 s=s.replace(orig,new)
p.write_text(s,"utf-8")


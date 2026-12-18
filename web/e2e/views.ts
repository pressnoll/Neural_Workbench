import {test,expect} from "@playwright/test";
test("switch views",async ({page})=>{
 await page.goto("/");
 const app=page.frameLocator("iframe");
 for (const [label,view] of [["Structure","structure"],["2D Graph","graph"],["3D Explorer","lab"],["Debug","debug"],["Runtime","runtime"]]){
   await app.getByRole("button",{name:label,exact:true}).click();
   await expect(app.locator("#stage")).toHaveClass(view);
 }
});

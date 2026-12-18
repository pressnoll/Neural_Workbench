import {expect, test} from "vitest";
import {renderToStaticMarkup} from "react-dom/server";
import {App} from "./App";
test("loads the design reference",()=>expect(renderToStaticMarkup(<App/>)).toContain('/prototype.html'));

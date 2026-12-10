import { useEffect } from "react";

// Closes a menu/dropdown on a click outside its element. Shared by every
// menu that follows the same open/close pattern (File menu, account menu,
// the Classes panel's row menu).
export function useOutsideClose(ref, close) {
  useEffect(() => {
    function onDocClick(e) {
      if (ref.current && !ref.current.contains(e.target)) close();
    }
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [ref, close]);
}

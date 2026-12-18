import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { loadContract, type Contract } from "../lib/interface";

const InterfaceContext = createContext<Contract | null>(null);
export const useInterface = () => useContext(InterfaceContext);

export function InterfaceProvider({ children }: { children: ReactNode }) {
  const [contract, setContract] = useState<Contract | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    loadContract()
      .then((c) => {
        if (active) {
          setContract(c);
          setError("");
        }
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, [attempt]);
  return (
    <InterfaceContext.Provider value={contract}>
      {error ? (
        <div className="contract-error" role="alert">
          Options could not be loaded: {error}{" "}
          <button onClick={() => setAttempt((a) => a + 1)}>Retry</button>
        </div>
      ) : null}
      {children}
    </InterfaceContext.Provider>
  );
}

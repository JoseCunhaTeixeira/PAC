import { ComputingPage } from "./computing";
import { PassiveIcon } from "../kit/icons";

export default function PassiveComputingPage() {
  return (
    <ComputingPage
      mode="passive"
      title="Passive computing"
      subtitle="Compute dispersion images from ambient noise"
      icon={<PassiveIcon size={24} />}
      art="passive"
      needsSources={false}
    />
  );
}

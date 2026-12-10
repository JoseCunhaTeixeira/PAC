import { ComputingPage } from "./computing";
import { ActiveIcon } from "../kit/icons";

export default function ActiveComputingPage() {
  return (
    <ComputingPage
      mode="active"
      title="Active computing"
      subtitle="Compute dispersion images from active shots"
      icon={<ActiveIcon size={24} />}
      art="active"
      needsSources
    />
  );
}

// Visualization's meshes: each of the made line's SPECFEM2D runs' mesh, as write_line drew it
// (its picture) and wrote it (Gmsh's file, downloaded: `gmsh <file>` opens it), named for the
// shots it makes.

import { MeshIcon } from "../../components/icons";
import { Card, Empty, Failed, Loading } from "../../components/kit";
import { useJson } from "../../components/viz/useJson";
import { lineUrls } from "../api";

/** A run's name (write_line's) said: the shot it makes, every shot (a ground the same all along),
 * or the shots at one depth. */
function runTitle(name: string): string {
  const shot = /^shot(\d+)$/.exec(name);
  if (shot) return `Shot ${Number(shot[1])}`;
  if (name === "all_shots") return "Every shot";
  const down = /^shots_(.+)_m_down$/.exec(name);
  return down ? `The shots ${down[1]} m down` : name;
}

export function MeshesPanel({ line }: { line: string }) {
  const meshes = useJson<string[]>(lineUrls.meshes(line));
  if (meshes.error) return <Failed title="The line's meshes could not be listed">{meshes.error}</Failed>;
  if (!meshes.data) return <Loading what="Listing the line's meshes…" height={360} />;
  if (meshes.data.length === 0) return <Empty title="The line holds no mesh." />;
  return (
    <div className="meshes">
      {meshes.data.map((name) => (
        <Card
          key={name}
          title={runTitle(name)}
          icon={<MeshIcon size={17} />}
          hint="Its SPECFEM2D run's mesh, as Gmsh made it"
          aside={
            <a
              className="button secondary"
              href={lineUrls.mesh(line, `${name}.msh`)}
              download
              data-tip={"Gmsh's file of the mesh\ngmsh <file> opens it"}
            >
              Download {name}.msh
            </a>
          }
        >
          <img className="mesh" src={lineUrls.mesh(line, `${name}.png`)} alt={`${runTitle(name)}: its run's mesh`} />
        </Card>
      ))}
    </div>
  );
}

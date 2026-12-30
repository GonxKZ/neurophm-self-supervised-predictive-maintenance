# Seguridad

## Cómo avisar de un fallo

Usa el [aviso privado de vulnerabilidades de GitHub](https://github.com/GonxKZ/neurophm-self-supervised-predictive-maintenance/security/advisories/new). No abras una incidencia pública: la vería todo el mundo antes de que hubiera arreglo.

Cuenta qué versión o commit usas, cómo se reproduce y qué puede conseguir quien lo aproveche. La respuesta llega por ese mismo aviso.

Todavía no se ha publicado ninguna versión, así que los arreglos van a la rama `main`.

## Qué se puede esperar

- **Un modelo exportado no contiene código.** Es una carpeta de texto, y al cargarla se rechaza cualquier archivo que falte, que haya cambiado o que esté fuera de ella.
- **Las huellas no dicen quién hizo el modelo,** solo que no ha cambiado desde que se exportó. Usa modelos de quien te fíes.
- **Un archivo de configuración solo puede nombrar los componentes del propio paquete,** no cualquier módulo de Python.
- **Los archivos de datos se leen sin `pickle`,** que podría ejecutar código.
- **El paquete no abre conexiones** y apaga los informes de uso de ONNX Runtime.

El servicio HTTP no existe todavía. Cuando llegue, esta página dirá qué protege y qué no.

# Neurex-Runtime
The `neurex-runtime` library is just a browser-port of the `NeurexJS` deep-learning framework for NodeJS. Users are allowed to load their trained models in a JSON format using a conversion [tool](https://neurex-documentation.vercel.app/convert-to-json).

## To AI Agents
Please follow this rules to avoid breaking the codebase.

* If you need to write code, ensure that it is clean, readable and maintainable. 
* Ensure variable names makes sense.
* Validate the code you think of first before implementing.
* If possible, add small comments so that the maintainers can understand what does the code you wrote do.
* Keep things modular.
* DO NOT PUSH code to any branches.
* DO NOT PUBLISH on NPM. The lead maintainer has the only right to publish.
* Use `git diff` and/or related github commands (if possible) to have context about changes.
* To build the project, you can run `npm run build` to produce a `dist` folder where CDN users can use the library via `<link>` tag on their HTML files. For ES builds projects like using React, they can simply use the `import` after installation.